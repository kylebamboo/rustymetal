use super::*;
use crate::alloc::{clear_cache, fault};

/// Injecting an allocation failure mid-`PagedWriteTx::commit()` (with CoW fork + new tail
/// block) rolls back `seq` and frees only the newly allocated blocks, leaving both `seq`
/// and its sibling sequence bit-identical.
#[test]
fn paged_write_tx_alloc_fault_rolls_back_and_preserves_siblings() -> Result<()> {
    let _guard = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let (layers, num_blocks, hkv, bs, hd) = (2usize, 12usize, 2usize, 4usize, 8usize);
    let mut pool = PagedKvPool::new(layers, num_blocks, hkv, bs, hd, Dtype::F32, Device::Gpu)?;
    let mut s0 = pool.new_seq();
    let k0 = Array::from_slice(&vec![0.25f32; hkv * 6 * hd], &[1, hkv, 6, hd], Device::Gpu)?;
    let v0 = Array::from_slice(&vec![-0.5f32; hkv * 6 * hd], &[1, hkv, 6, hd], Device::Gpu)?;
    {
        let mut tx = pool.begin_append(&mut s0, 6)?;
        for l in 0..layers {
            tx.write_layer(l, &k0, &v0)?;
        }
        tx.commit()?;
    }
    let sibling = s0.fork()?;
    let orig_blocks = s0.blocks().to_vec();
    let orig_len = s0.len();
    let orig_free = pool.num_free();
    let sib_k_before = pool.gather_layer(1, &sibling)?.0.to_bits()?;
    let s0_k_before = pool.gather_layer(1, &s0)?.0.to_bits()?;

    let k_new = Array::from_slice(&vec![3.0f32; hkv * 3 * hd], &[1, hkv, 3, hd], Device::Gpu)?
        .try_astype(Dtype::F16)?;
    let v_new = Array::from_slice(&vec![4.0f32; hkv * 3 * hd], &[1, hkv, 3, hd], Device::Gpu)?
        .try_astype(Dtype::F16)?;
    let res = (|| -> Result<()> {
        let mut tx = pool.begin_append(&mut s0, 3)?;
        for l in 0..layers {
            tx.write_layer(l, &k_new, &v_new)?;
        }
        fault::fail_after(0);
        let r = tx.commit();
        fault::clear();
        r
    })();
    fault::clear();
    assert!(res.is_err(), "expected injected alloc fault during commit()");
    assert_eq!(s0.len(), orig_len, "seq.len must stay unchanged on rollback");
    assert_eq!(s0.blocks(), orig_blocks.as_slice(), "seq.blocks must stay unchanged on rollback");
    assert_eq!(pool.num_free(), orig_free, "newly allocated CoW+tail blocks must be freed on rollback");
    assert_eq!(pool.refcount(orig_blocks[1]), 2, "old CoW block refcount must stay retained");
    assert_eq!(pool.gather_layer(1, &sibling)?.0.to_bits()?, sib_k_before, "sibling K corrupted");
    assert_eq!(pool.gather_layer(1, &s0)?.0.to_bits()?, s0_k_before, "seq K corrupted");
    drop(sibling);
    drop(s0);
    assert_eq!(pool.num_free(), num_blocks, "all blocks returned after drop");
    Ok(())
}

/// Gate #1 Empirical Proof (`rmx-safety` §6.2):
/// 4-plane TQ4 `PagedWriteTx::commit` under `fault::fail_after(0)` AND live external `(qs/meta)`
/// references keeps `seq` and sibling `qs`/`meta` bit-identical, restores `num_free()==orig_free`,
/// and frees every backing GPU `Storage` buffer after `Drop` + `clear_cache()`.
#[test]
fn paged_tq4_alloc_fault_rollback() -> Result<()> {
    let _guard = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    clear_cache();
    let mut tracked_bufs = Vec::new();
    {
        let (layers, num_blocks, hkv, bs, hd) = (3usize, 12usize, 2usize, 4usize, 64usize);
        let mut pool = PagedKvPool::new_with_config(
            layers,
            num_blocks,
            hkv,
            bs,
            hd,
            Dtype::BF16,
            Device::Gpu,
            Some(KvQuant::Tq4),
            false,
        )?;
        assert_eq!(pool.single_block_bytes(), 2 * layers * hkv * bs * 34);
        let mut s0 = pool.new_seq();
        let k0_vals: Vec<f32> = (0..hkv * 6 * hd).map(|i| ((i * 19 % 97) as f32 - 48.0) * 0.02).collect();
        let v0_vals: Vec<f32> = (0..hkv * 6 * hd).map(|i| ((i * 23 % 89) as f32 - 44.0) * 0.02).collect();
        let k0 = Array::from_slice(&k0_vals, &[1, hkv, 6, hd], Device::Gpu)?.try_astype(Dtype::BF16)?;
        let v0 = Array::from_slice(&v0_vals, &[1, hkv, 6, hd], Device::Gpu)?.try_astype(Dtype::BF16)?;
        {
            let mut tx = pool.begin_append(&mut s0, 6)?;
            for l in 0..layers {
                tx.write_layer(l, &k0, &v0)?;
            }
            tx.commit()?;
        }
        let sibling = s0.fork()?;
        let orig_blocks = s0.blocks().to_vec();
        let orig_len = s0.len();
        let orig_free = pool.num_free();

        let snap_planes = |p: &PagedKvPool, seq: &PagedSeq| -> Result<Vec<Vec<u32>>> {
            let (kp, vp) = p.gather_layer_planes(1, seq)?;
            let (kq, km) = kp.as_tq4().ok_or_else(|| Error::Internal("expected Tq4 K".into()))?;
            let (vq, vm) = vp.as_tq4().ok_or_else(|| Error::Internal("expected Tq4 V".into()))?;
            Ok(vec![kq.to_bits()?, km.to_bits()?, vq.to_bits()?, vm.to_bits()?])
        };
        let sib_before = snap_planes(&pool, &sibling)?;
        let s0_before = snap_planes(&pool, &s0)?;

        let k_new = Array::from_slice(&vec![1.25f32; hkv * 3 * hd], &[1, hkv, 3, hd], Device::Gpu)?
            .try_astype(Dtype::BF16)?;
        let v_new = Array::from_slice(&vec![-0.75f32; hkv * 3 * hd], &[1, hkv, 3, hd], Device::Gpu)?
            .try_astype(Dtype::BF16)?;

        // 1. Live external reference to V `meta` plane triggers pinned 4-plane donation refusal + rollback.
        {
            let held_meta = pool.v_plane(1)?.as_tq4().ok_or_else(|| Error::Internal("tq4".into()))?.1.clone();
            let err = (|| -> Result<()> {
                let mut tx = pool.begin_append(&mut s0, 3)?;
                for l in 0..layers {
                    tx.write_layer(l, &k_new, &v_new)?;
                }
                tx.commit()
            })()
            .unwrap_err();
            drop(held_meta);
            assert!(
                matches!(&err, Error::InvalidArgument(m) if m == super::super::tq4::ERR_PAGED_DONATION),
                "unexpected donation error: {err:?}"
            );
            assert_eq!(s0.len(), orig_len);
            assert_eq!(s0.blocks(), orig_blocks.as_slice());
            assert_eq!(pool.num_free(), orig_free);
            assert_eq!(snap_planes(&pool, &sibling)?, sib_before);
            assert_eq!(snap_planes(&pool, &s0)?, s0_before);
        }

        // 2. Allocation fault (`fault::fail_after(0)`) during commit rolls back all 4 planes & blocks.
        let res = (|| -> Result<()> {
            let mut tx = pool.begin_append(&mut s0, 3)?;
            for l in 0..layers {
                tx.write_layer(l, &k_new, &v_new)?;
            }
            fault::fail_after(0);
            let r = tx.commit();
            fault::clear();
            r
        })();
        fault::clear();
        assert!(res.is_err(), "expected injected alloc fault during TQ4 commit()");
        assert_eq!(s0.len(), orig_len);
        assert_eq!(s0.blocks(), orig_blocks.as_slice());
        assert_eq!(pool.num_free(), orig_free);
        assert_eq!(pool.refcount(orig_blocks[1]), 2);
        assert_eq!(snap_planes(&pool, &sibling)?, sib_before);
        assert_eq!(snap_planes(&pool, &s0)?, s0_before);

        drop(sibling);
        drop(s0);
        assert_eq!(pool.num_free(), num_blocks);
        for l in 0..layers {
            let mut arrs = Vec::new();
            pool.k_plane(l)?.push_arrays(&mut arrs);
            pool.v_plane(l)?.push_arrays(&mut arrs);
            for a in arrs {
                if let Some(st) = a.storage() {
                    tracked_bufs.push(Arc::downgrade(&st));
                }
            }
        }
    }
    clear_cache();
    for (idx, w) in tracked_bufs.iter().enumerate() {
        assert!(w.upgrade().is_none(), "PagedKvPool TQ4 buffer[{idx}] leaked after drop + clear_cache");
    }
    Ok(())
}

/// Verifies `PagedKvPool::gather_layer` returns `[1, Hkv, seq.len, D]` in `self.dtype` in original
/// unrotated K/V space (`0-ULP` vs dequant/unrotate) across boundary `Q8`, interior `Tq4`, and
/// interior `TqK8V4`, plus quantised query-dtype and rank/batch guards on `try_attention_layer_batch`.
#[test]
fn paged_tq4_gather_layer_unrotated_and_dtype_guards() -> Result<()> {
    let (layers, num_blocks, h, hkv, bs, hd, len) = (3usize, 8usize, 4usize, 2usize, 4usize, 64usize, 6usize);
    let k_vals: Vec<f32> = (0..hkv * len * hd).map(|i| (((i * 17 + 3) % 83) as f32 - 41.0) * 0.025).collect();
    let v_vals: Vec<f32> = (0..hkv * len * hd).map(|i| (((i * 29 + 5) % 79) as f32 - 39.0) * 0.025).collect();
    let k = Array::from_slice(&k_vals, &[1, hkv, len, hd], Device::Gpu)?.try_astype(Dtype::BF16)?;
    let v = Array::from_slice(&v_vals, &[1, hkv, len, hd], Device::Gpu)?.try_astype(Dtype::BF16)?;

    for qmode in [KvQuant::Tq4, KvQuant::TqK8V4] {
        let mut pool = PagedKvPool::new_with_config(layers, num_blocks, hkv, bs, hd, Dtype::BF16, Device::Gpu, Some(qmode), true)?;
        let mut seq = pool.new_seq();
        {
            let mut tx = pool.begin_append(&mut seq, len)?;
            for l in 0..layers {
                tx.write_layer(l, &k, &v)?;
            }
            tx.commit()?;
        }

        // Layer 0 (boundary Q8): dequantized to [1, Hkv, len, D] BF16, 0-ULP vs Q8 dequant.
        let (gk0, gv0) = pool.gather_layer(0, &seq)?;
        assert_eq!(gk0.shape(), &[1, hkv, len, hd]);
        assert_eq!(gv0.shape(), &[1, hkv, len, hd]);
        assert_eq!(gk0.dtype(), Dtype::BF16);
        assert_eq!(gv0.dtype(), Dtype::BF16);
        let want_k0 = Array::try_kv_dequantize(&k.try_kv_quantize(KvQuant::Q8)?, hd, KvQuant::Q8, Dtype::BF16)?;
        let want_v0 = Array::try_kv_dequantize(&v.try_kv_quantize(KvQuant::Q8)?, hd, KvQuant::Q8, Dtype::BF16)?;
        assert_eq!(gk0.to_bits()?, want_k0.to_bits()?, "{qmode:?} boundary Q8 gather K mismatch");
        assert_eq!(gv0.to_bits()?, want_v0.to_bits()?, "{qmode:?} boundary Q8 gather V mismatch");

        // Layer 1 (interior Tq4 or TqK8V4): [1, Hkv, len, D] BF16 in original unrotated space.
        let (gk1, gv1) = pool.gather_layer(1, &seq)?;
        assert_eq!(gk1.shape(), &[1, hkv, len, hd]);
        assert_eq!(gv1.shape(), &[1, hkv, len, hd]);
        assert_eq!(gk1.dtype(), Dtype::BF16);
        assert_eq!(gv1.dtype(), Dtype::BF16);
        let (vq, vm) = Array::try_kv_tq4_encode(&v, 1, true)?;
        let want_v1 = Array::try_kv_tq4_rotate(&Array::try_kv_tq4_decode(&vq, &vm, Dtype::BF16)?, 1, hkv as u32, true, true)?;
        assert_eq!(gv1.to_bits()?, want_v1.to_bits()?, "{qmode:?} interior gather V mismatch");
        if qmode == KvQuant::Tq4 {
            let (kq, km) = Array::try_kv_tq4_encode(&k, 1, false)?;
            let want_k1 = Array::try_kv_tq4_rotate(&Array::try_kv_tq4_decode(&kq, &km, Dtype::BF16)?, 1, hkv as u32, false, true)?;
            assert_eq!(gk1.to_bits()?, want_k1.to_bits()?, "Tq4 interior gather K mismatch");
            // Confirm gathered values are close to original unrotated K/V (not rotated space).
            let gk1_f = gk1.try_astype(Dtype::F32)?.to_vec()?;
            let k_f = k.try_astype(Dtype::F32)?.to_vec()?;
            let max_diff = reference::check::max_abs_diff(&gk1_f, &k_f);
            assert!(max_diff < 0.25, "Tq4 gather_layer K not unrotated: max_diff={max_diff}");
        } else {
            assert_eq!(gk1.to_bits()?, want_k0.to_bits()?, "TqK8V4 interior gather K mismatch");
        }

        // Mixed query dtype F16 against BF16 quantised pool rejected with InvalidArgument.
        let q_f16 = Array::from_slice(&vec![0.1f32; h * hd], &[1, h, 1, hd], Device::Gpu)?.try_astype(Dtype::F16)?;
        assert!(matches!(
            pool.try_attention_layer(0, &seq, &q_f16, 0.125, 5, AttnImpl::Exact),
            Err(Error::InvalidArgument(_))
        ));
        // Non-4D and batch-mismatch queries rejected before indexing.
        let q_3d = Array::from_slice(&vec![0.1f32; h * hd], &[h, 1, hd], Device::Gpu)?.try_astype(Dtype::BF16)?;
        assert!(matches!(
            pool.try_attention_layer_batch(1, &[&seq], &q_3d, 0.125, &[5], AttnImpl::Exact),
            Err(Error::InvalidArgument(_))
        ));
        let q_b2 = Array::from_slice(&vec![0.1f32; 2 * h * hd], &[2, h, 1, hd], Device::Gpu)?.try_astype(Dtype::BF16)?;
        assert!(matches!(
            pool.try_attention_layer_batch(0, &[&seq], &q_b2, 0.125, &[5], AttnImpl::Exact),
            Err(Error::InvalidArgument(_))
        ));
    }
    Ok(())
}

/// Slice 2A fault-rollback proof (`approved-spec.md`):
/// Injecting `fault::fail_after(0)` mid-`B=2` `PagedBatchWriteTx::commit_with_roots()` (with
/// shared partial-tail CoW + new tail blocks + a third sibling holding the prefix) rolls back
/// `seq.len()`, `seq.blocks()`, sibling bits, and `pool.num_free()` across both dense and TQ4
/// pools, and subsequent valid batch steps succeed.
#[test]
fn paged_batch_tx_fault_rollback() -> Result<()> {
    let _guard = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    for (quant, dt, hd) in [(None, Dtype::F32, 8usize), (Some(KvQuant::Tq4), Dtype::BF16, 64usize)] {
        let (layers, num_blocks, h, hkv, bs) = (3usize, 20usize, 4usize, 2usize, 4usize);
        let mut pool = PagedKvPool::new_with_config(
            layers,
            num_blocks,
            hkv,
            bs,
            hd,
            dt,
            Device::Gpu,
            quant,
            quant.is_some(),
        )?;
        let mk_arr = |seed: usize, shape: &[usize]| -> Result<Array> {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = (0..n)
                .map(|i| ((((i + seed) * 19) % 97) as f32 - 48.0) * 0.02)
                .collect();
            let a = Array::from_slice(&v, shape, Device::Gpu)?;
            if dt == Dtype::F32 { Ok(a) } else { a.try_astype(dt) }
        };
        // Seed 6 tokens (1 full block + 2 tokens in partial tail block 1).
        let mut s_pref = pool.new_seq();
        let k0 = mk_arr(1, &[1, hkv, 6, hd])?;
        let v0 = mk_arr(2, &[1, hkv, 6, hd])?;
        {
            let mut tx = pool.begin_append(&mut s_pref, 6)?;
            for l in 0..layers {
                tx.write_layer(l, &k0, &v0)?;
            }
            tx.commit()?;
        }
        // Fork into 3 sequences sharing block 0 and partial tail block 1 (refcount == 3).
        let mut s0 = s_pref.fork()?;
        let mut s1 = s_pref.fork()?;
        let sibling = s_pref;
        let orig_b0 = s0.blocks().to_vec();
        let orig_b1 = s1.blocks().to_vec();
        let orig_len = s0.len();
        let orig_free = pool.num_free();
        assert_eq!(pool.refcount(orig_b0[1]), 3);

        let snap = |p: &PagedKvPool, seq: &PagedSeq| -> Result<Vec<Vec<u32>>> {
            let mut out = Vec::with_capacity(layers * 2);
            for l in 0..layers {
                let (gk, gv) = p.gather_layer(l, seq)?;
                out.push(gk.to_bits()?);
                out.push(gv.to_bits()?);
            }
            Ok(out)
        };
        let sib_before = snap(&pool, &sibling)?;
        let s0_before = snap(&pool, &s0)?;
        let s1_before = snap(&pool, &s1)?;

        // Ragged B=2 step: s0 appends 3 tokens (CoW tail + 1 new block), s1 appends 1 token (CoW tail).
        let q0 = mk_arr(10, &[1, h, 3, hd])?;
        let k_a = mk_arr(11, &[1, hkv, 3, hd])?;
        let v_a = mk_arr(12, &[1, hkv, 3, hd])?;
        let q1 = mk_arr(20, &[1, h, 1, hd])?;
        let k_b = mk_arr(21, &[1, hkv, 1, hd])?;
        let v_b = mk_arr(22, &[1, hkv, 1, hd])?;
        let scale = 1.0 / (hd as f32).sqrt();

        // 1. Live external reference refuses donation and rolls back cleanly.
        {
            let held = match pool.k_plane(1)? {
                KvPlane::Single(a) => a.clone(),
                KvPlane::Tq4 { meta, .. } => meta.clone(),
                KvPlane::Sealed(_) => unreachable!(),
            };
            let err = (|| -> Result<()> {
                let mut seqs = [&mut s0, &mut s1];
                let mut tx = pool.begin_batch_append(&mut seqs, &[3, 1])?;
                let mut last_outs = Vec::new();
                for l in 0..layers {
                    last_outs = tx.write_and_attend_layer(
                        l,
                        &[SlotQkv { q: &q0, k: &k_a, v: &v_a }, SlotQkv { q: &q1, k: &k_b, v: &v_b }],
                        scale,
                        AttnImpl::Exact,
                        ExecMode::Exact,
                    )?;
                }
                let refs: Vec<&Array> = last_outs.iter().collect();
                tx.commit_with_roots(&refs)
            })()
            .unwrap_err();
            drop(held);
            let want_err = if quant.is_some() {
                super::super::tq4::ERR_PAGED_DONATION
            } else {
                "PagedWriteTx: cannot mutate pool in place while external references to k_pool/v_pool are live"
            };
            assert!(
                matches!(&err, Error::InvalidArgument(m) if m == want_err),
                "quant={quant:?} unexpected donation error: {err:?}"
            );
            assert_eq!(s0.len(), orig_len);
            assert_eq!(s1.len(), orig_len);
            assert_eq!(s0.blocks(), orig_b0.as_slice());
            assert_eq!(s1.blocks(), orig_b1.as_slice());
            assert_eq!(pool.num_free(), orig_free);
            assert_eq!(pool.refcount(orig_b0[1]), 3);
        }

        // 2. Injected `fault::fail_after(0)` mid-`commit_with_roots()` rolls back atomically.
        let res = (|| -> Result<()> {
            let mut seqs = [&mut s0, &mut s1];
            let mut tx = pool.begin_batch_append(&mut seqs, &[3, 1])?;
            assert!(tx.pool().num_free() < orig_free, "CoW + tail blocks reserved before commit");
            let mut last_outs = Vec::new();
            for l in 0..layers {
                last_outs = tx.write_and_attend_layer(
                    l,
                    &[SlotQkv { q: &q0, k: &k_a, v: &v_a }, SlotQkv { q: &q1, k: &k_b, v: &v_b }],
                    scale,
                    AttnImpl::Exact,
                    ExecMode::Exact,
                )?;
            }
            let refs: Vec<&Array> = last_outs.iter().collect();
            fault::fail_after(0);
            let r = tx.commit_with_roots(&refs);
            fault::clear();
            r
        })();
        fault::clear();
        assert!(res.is_err(), "quant={quant:?} expected injected alloc fault during commit_with_roots");
        assert_eq!(s0.len(), orig_len, "s0.len must stay unchanged on rollback");
        assert_eq!(s1.len(), orig_len, "s1.len must stay unchanged on rollback");
        assert_eq!(s0.blocks(), orig_b0.as_slice(), "s0.blocks must stay unchanged on rollback");
        assert_eq!(s1.blocks(), orig_b1.as_slice(), "s1.blocks must stay unchanged on rollback");
        assert_eq!(pool.num_free(), orig_free, "CoW + tail blocks must be freed on rollback");
        assert_eq!(pool.refcount(orig_b0[1]), 3, "shared tail block refcount must stay retained");
        assert_eq!(snap(&pool, &sibling)?, sib_before, "sibling corrupted on rollback");
        assert_eq!(snap(&pool, &s0)?, s0_before, "s0 corrupted on rollback");
        assert_eq!(snap(&pool, &s1)?, s1_before, "s1 corrupted on rollback");

        // 3. Subsequent valid B=2 batch step succeeds and commits both slots cleanly.
        {
            let mut seqs = [&mut s0, &mut s1];
            let mut tx = pool.begin_batch_append(&mut seqs, &[3, 1])?;
            let mut last_outs = Vec::new();
            for l in 0..layers {
                last_outs = tx.write_and_attend_layer(
                    l,
                    &[SlotQkv { q: &q0, k: &k_a, v: &v_a }, SlotQkv { q: &q1, k: &k_b, v: &v_b }],
                    scale,
                    AttnImpl::Exact,
                    ExecMode::Exact,
                )?;
            }
            let refs: Vec<&Array> = last_outs.iter().collect();
            tx.commit_with_roots(&refs)?;
            assert_eq!(last_outs[0].shape(), &[1, h, 3, hd]);
            assert_eq!(last_outs[1].shape(), &[1, h, 1, hd]);
        }
        assert_eq!(s0.len(), 9);
        assert_eq!(s1.len(), 7);
        assert_eq!(s0.blocks()[0], orig_b0[0]);
        assert_eq!(s1.blocks()[0], orig_b0[0]);
        assert_ne!(s0.blocks()[1], orig_b0[1], "s0 must CoW-diverge partial tail");
        assert_ne!(s1.blocks()[1], orig_b0[1], "s1 must CoW-diverge partial tail");
        assert_ne!(s0.blocks()[1], s1.blocks()[1], "s0 and s1 must get distinct CoW blocks");
        assert_eq!(pool.refcount(orig_b0[1]), 1, "old tail retained only by sibling after commit");
        assert_eq!(snap(&pool, &sibling)?, sib_before, "sibling must remain bit-identical after CoW commit");

        drop(sibling);
        drop(s0);
        drop(s1);
        assert_eq!(pool.num_free(), num_blocks, "all blocks returned after drop");
    }
    Ok(())
}

/// Item 1 regression: recurrent `PagedKvPool` refuses `begin_append`, refuses `PagedBatchWriteTx`
/// missing any recurrent layer's fresh `set_linear_state`, and atomically rolls back `seq.linear`
/// and CoW/tail blocks when `crate::eval` faults inside `commit_with_roots` AFTER staging all
/// recurrent layers.
#[test]
fn paged_batch_tx_recurrent_eval_fault_rolls_back_linear_state() -> Result<()> {
    let _guard = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let (layers, num_blocks, h, hkv, bs, hd) = (2usize, 16usize, 2usize, 2usize, 4usize, 8usize);
    let mut pool = PagedKvPool::new(layers, num_blocks, hkv, bs, hd, Dtype::F32, Device::Gpu)?;
    pool.geom = PagedPoolGeometry {
        paged_layers: 2,
        hkv,
        head_dim: hd,
        layer_to_pool: vec![None, Some(0), None, Some(1)],
        has_recurrent: true,
        recurrent_layers: vec![0, 2],
        swa_specs: Vec::new(),
        layer_to_swa: vec![None; 4],
        irope_specs: Vec::new(),
        layer_to_irope: vec![None; 4],
    };
    let mut s0 = pool.new_seq();
    let q0 = Array::from_slice(&vec![0.1f32; h * 6 * hd], &[1, h, 6, hd], Device::Gpu)?;
    let k0 = Array::from_slice(&vec![0.25f32; hkv * 6 * hd], &[1, hkv, 6, hd], Device::Gpu)?;
    let v0 = Array::from_slice(&vec![-0.5f32; hkv * 6 * hd], &[1, hkv, 6, hd], Device::Gpu)?;
    let mk_lin = |v_conv: f32, v_s: f32| -> Result<crate::linear::LinearState> {
        Ok(crate::linear::LinearState {
            conv: Array::from_slice(&[v_conv; 8], &[1, 2, 4], Device::Gpu)?,
            s: Array::from_slice(&[v_s; 4], &[1, 1, 2, 2], Device::Gpu)?,
        })
    };
    let scale = 1.0 / (hd as f32).sqrt();
    {
        let mut seqs = [&mut s0];
        let mut tx = pool.begin_batch_append(&mut seqs, &[6])?;
        let mut last = Vec::new();
        for l in 0..layers {
            last = tx.write_and_attend_layer(l, &[SlotQkv { q: &q0, k: &k0, v: &v0 }], scale, AttnImpl::Exact, ExecMode::Exact)?;
        }
        tx.set_linear_state(0, 0, mk_lin(1.25, 2.5)?)?;
        tx.set_linear_state(0, 2, mk_lin(-3.5, 4.75)?)?;
        let refs: Vec<&Array> = last.iter().collect();
        tx.commit_with_roots(&refs)?;
    }
    let sibling = s0.fork()?;
    let orig_blocks = s0.blocks().to_vec();
    let orig_free = pool.num_free();
    let l0_before = (s0.linear_state(0).unwrap().conv.to_bits()?, s0.linear_state(0).unwrap().s.to_bits()?);
    let l2_before = (s0.linear_state(2).unwrap().conv.to_bits()?, s0.linear_state(2).unwrap().s.to_bits()?);
    let sib_k_before = pool.gather_layer(1, &sibling)?.0.to_bits()?;

    // 1. Raw positive-token begin_append refused before mutation.
    assert!(matches!(pool.begin_append(&mut s0, 2), Err(Error::Unsupported(_))));
    assert_eq!((s0.len(), s0.blocks(), pool.num_free()), (6, orig_blocks.as_slice(), orig_free));

    // 2. Partial recurrent staging (layer 0 staged, layer 2 omitted) fails closed before eval.
    let q_new = Array::from_slice(&vec![0.2f32; h * 3 * hd], &[1, h, 3, hd], Device::Gpu)?;
    let k_new = Array::from_slice(&vec![0.75f32; hkv * 3 * hd], &[1, hkv, 3, hd], Device::Gpu)?;
    let v_new = Array::from_slice(&vec![-0.25f32; hkv * 3 * hd], &[1, hkv, 3, hd], Device::Gpu)?;
    let one_c = Array::from_slice(&[1.0f32; 8], &[1, 2, 4], Device::Gpu)?;
    let one_s = Array::from_slice(&[1.0f32; 4], &[1, 1, 2, 2], Device::Gpu)?;
    crate::eval(&[&q_new, &k_new, &v_new, &one_c, &one_s])?;
    {
        let mut seqs = [&mut s0];
        let mut tx = pool.begin_batch_append(&mut seqs, &[3])?;
        let mut last = Vec::new();
        for l in 0..layers {
            last = tx.write_and_attend_layer(l, &[SlotQkv { q: &q_new, k: &k_new, v: &v_new }], scale, AttnImpl::Exact, ExecMode::Exact)?;
        }
        tx.set_linear_state(0, 0, mk_lin(9.0, 9.0)?)?;
        let refs: Vec<&Array> = last.iter().collect();
        assert!(matches!(tx.commit_with_roots(&refs), Err(Error::Unsupported(_))));
    }
    assert_eq!((s0.len(), s0.blocks(), pool.num_free()), (6, orig_blocks.as_slice(), orig_free));
    assert_eq!((s0.linear_state(0).unwrap().conv.to_bits()?, s0.linear_state(0).unwrap().s.to_bits()?), l0_before);
    assert_eq!((s0.linear_state(2).unwrap().conv.to_bits()?, s0.linear_state(2).unwrap().s.to_bits()?), l2_before);

    // 3. Evaluator failure after an earlier block group materializes.
    let res = (|| -> Result<()> {
        let mut seqs = [&mut s0];
        let mut tx = pool.begin_batch_append(&mut seqs, &[3])?;
        let mut last = Vec::new();
        for l in 0..layers {
            last = tx.write_and_attend_layer(l, &[SlotQkv { q: &q_new, k: &k_new, v: &v_new }], scale, AttnImpl::Exact, ExecMode::Exact)?;
        }
        for rl in [0usize, 2] {
            let prev = tx.linear_state(0, rl).unwrap();
            let next = crate::linear::LinearState {
                conv: prev.conv.try_binary(&one_c, crate::BinaryOp::Add)?,
                s: prev.s.try_binary(&one_s, crate::BinaryOp::Add)?,
            };
            tx.set_linear_state(0, rl, next)?;
        }
        let refs: Vec<&Array> = last.iter().collect();
        let probe = one_c.try_copy()?;
        let count_before = fault::count();
        probe.eval()?;
        let first_copy_allocs = fault::count() - count_before;
        assert!(first_copy_allocs > 0);
        let first_group = one_c.try_copy()?;
        fault::fail_after(first_copy_allocs);
        let r = tx.commit_with_block_roots(&refs, vec![vec![first_group.clone()], last.clone()]);
        fault::clear();
        assert!(first_group.is_evaluated(), "the first block must materialize before failure");
        r
    })();
    fault::clear();
    assert!(res.is_err(), "expected injected alloc fault after first block materialized");
    assert_eq!((s0.len(), s0.blocks(), pool.num_free()), (6, orig_blocks.as_slice(), orig_free));
    assert_eq!(pool.refcount(orig_blocks[1]), 2, "old CoW block refcount must stay retained");
    assert_eq!((s0.linear_state(0).unwrap().conv.to_bits()?, s0.linear_state(0).unwrap().s.to_bits()?), l0_before);
    assert_eq!((s0.linear_state(2).unwrap().conv.to_bits()?, s0.linear_state(2).unwrap().s.to_bits()?), l2_before);
    assert_eq!(pool.gather_layer(1, &sibling)?.0.to_bits()?, sib_k_before);

    // 4. Subsequent clean commit succeeds and updates both recurrent layers atomically.
    {
        let mut seqs = [&mut s0];
        let mut tx = pool.begin_batch_append(&mut seqs, &[3])?;
        let mut last = Vec::new();
        for l in 0..layers {
            last = tx.write_and_attend_layer(l, &[SlotQkv { q: &q_new, k: &k_new, v: &v_new }], scale, AttnImpl::Exact, ExecMode::Exact)?;
        }
        for rl in [0usize, 2] {
            let prev = tx.linear_state(0, rl).unwrap();
            let next = crate::linear::LinearState {
                conv: prev.conv.try_binary(&one_c, crate::BinaryOp::Add)?,
                s: prev.s.try_binary(&one_s, crate::BinaryOp::Add)?,
            };
            tx.set_linear_state(0, rl, next)?;
        }
        let refs: Vec<&Array> = last.iter().collect();
        tx.commit_with_roots(&refs)?;
    }
    assert_eq!(s0.len(), 9);
    assert_ne!(s0.linear_state(0).unwrap().conv.to_bits()?, l0_before.0);
    assert_ne!(s0.linear_state(2).unwrap().s.to_bits()?, l2_before.1);
    assert_eq!((sibling.linear_state(0).unwrap().conv.to_bits()?, sibling.linear_state(0).unwrap().s.to_bits()?), l0_before);
    assert_eq!(pool.gather_layer(1, &sibling)?.0.to_bits()?, sib_k_before);
    drop(sibling);
    drop(s0);
    assert_eq!(pool.num_free(), num_blocks);
    Ok(())
}

/// Item 6 regression: `shortconv_recurrent_bytes` / `PagedPoolGeometry::recurrent_slot_bytes`
/// matches the exact retained GPU `Storage` allocations (both `conv` window and per-layer `s`
/// scan placeholder) across every `ShortConv` layer on LFM2.
#[test]
fn lfm2_shortconv_recurrent_slot_bytes_matches_retained_allocations() -> Result<()> {
    use crate::gguf::{ArrayValue, GgmlType, Gguf, Value};
    use crate::gguf_write::{GgufWriter, TensorSpec};
    let path = std::env::temp_dir().join(format!("rmx-lfm2-rec-bytes-{}.gguf", std::process::id()));
    let (d, nh, nkv, hd, k, ff, v) = (64usize, 1, 1, 64, 3, 64, 32);
    let pat = "CCACA"; // 3 ShortConv layers, 2 Attention layers
    let kv: Vec<u32> = pat.chars().map(|c| if c == 'A' { nkv as u32 } else { 0 }).collect();
    let md = vec![
        ("general.architecture".into(), Value::String("lfm2".into())),
        ("lfm2.block_count".into(), Value::U32(pat.len() as u32)),
        ("lfm2.context_length".into(), Value::U32(128)),
        ("lfm2.embedding_length".into(), Value::U32(d as u32)),
        ("lfm2.feed_forward_length".into(), Value::U32(ff as u32)),
        ("lfm2.attention.head_count".into(), Value::U32(nh as u32)),
        ("lfm2.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(kv))),
        ("lfm2.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("lfm2.rope.freq_base".into(), Value::F32(10000.0)),
        ("lfm2.shortconv.l_cache".into(), Value::U32(k as u32)),
        ("lfm2.vocab_size".into(), Value::U32(v as u32)),
    ];
    let mut specs = Vec::new();
    let mut blobs = Vec::new();
    let mut add = |name: String, shape: &[usize], val: f32| {
        let n: usize = shape.iter().product();
        blobs.push(vec![val; n].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims: shape.iter().rev().copied().collect() });
    };
    add("token_embd.weight".into(), &[v, d], 0.05);
    add("token_embd_norm.weight".into(), &[d], 1.0);
    for (i, ch) in pat.chars().enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        add(p("attn_norm.weight"), &[d], 1.0);
        add(p("ffn_norm.weight"), &[d], 1.0);
        if ch == 'C' {
            add(p("shortconv.in_proj.weight"), &[3 * d, d], 0.05);
            add(p("shortconv.conv.weight"), &[d, k], 0.1);
            add(p("shortconv.out_proj.weight"), &[d, d], 0.05);
        } else {
            add(p("attn_q.weight"), &[nh * hd, d], 0.05);
            add(p("attn_k.weight"), &[nkv * hd, d], 0.05);
            add(p("attn_v.weight"), &[nkv * hd, d], 0.05);
            add(p("attn_output.weight"), &[d, nh * hd], 0.05);
            add(p("attn_q_norm.weight"), &[hd], 1.0);
            add(p("attn_k_norm.weight"), &[hd], 1.0);
        }
        add(p("ffn_gate.weight"), &[ff, d], 0.05);
        add(p("ffn_up.weight"), &[ff, d], 0.05);
        add(p("ffn_down.weight"), &[d, ff], 0.05);
    }
    let mut w = GgufWriter::new(std::fs::File::create(&path).map_err(|e| Error::Io(e.to_string()))?, &md, specs)?;
    for b in &blobs {
        w.write_tensor(b)?;
    }
    w.finish()?;
    let model = Gguf::open(&path, Device::Gpu)?.load_model()?;
    let _ = std::fs::remove_file(&path);

    let cfg = super::super::KvCacheConfig::default();
    let mut pool = PagedKvPool::for_model(&model, 8, 4, &cfg)?;
    let mut seq = pool.new_seq();
    let _ = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[1, 2, 3, 4]], &[false])?;

    let mut seen = std::collections::HashMap::<usize, usize>::new();
    for l in 0..seq.linear_layers() {
        if let Some(st) = seq.linear_state(l) {
            for arr in [&st.conv, &st.s] {
                let stg = arr.storage().expect("evaluated GPU LinearState must hold Storage");
                seen.entry(Arc::as_ptr(&stg) as usize).or_insert_with(|| stg.buffer().len());
            }
        }
    }
    let retained: usize = seen.values().sum();
    let budgeted = PagedPoolGeometry::recurrent_slot_bytes(&model);
    assert_eq!(seen.len(), 6, "3 ShortConv layers retain 3 conv windows + 3 scan placeholders");
    assert_eq!(budgeted, shortconv_recurrent_bytes(3, k, d));
    assert_eq!(budgeted, retained, "reserved ShortConv budget must equal retained GPU Storage bytes");
    Ok(())
}

/// Simulates an offloaded MoE layer calling `crate::eval` mid-forward after an earlier attention
/// layer queued paged KV writes: (1) commit succeeds on GPU and CPU once all layers finish, and
/// (2) dropping the transaction uncommitted after a mid-forward error preserves CoW-shared blocks
/// and frees all newly allocated CoW/tail blocks.
#[test]
fn paged_batch_mid_loop_eval_commit_and_rollback() -> Result<()> {
    let _g = crate::alloc::fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let (layers, num_blocks, h, hkv, bs, hd) = (2usize, 12, 2, 2, 4, 8);
    let scale = 1.0f32 / (hd as f32).sqrt();
    for dev in [Device::Gpu, Device::Cpu] {
        let mut pool = PagedKvPool::new(layers, num_blocks, hkv, bs, hd, Dtype::F32, dev)?;
        let mut s0 = pool.new_seq();
        let k0 = Array::from_slice(&vec![0.25f32; hkv * 6 * hd], &[1, hkv, 6, hd], dev)?;
        let v0 = Array::from_slice(&vec![-0.5f32; hkv * 6 * hd], &[1, hkv, 6, hd], dev)?;
        {
            let mut tx = pool.begin_append(&mut s0, 6)?;
            for l in 0..layers {
                tx.write_layer(l, &k0, &v0)?;
            }
            tx.commit()?;
        }
        let mut s1 = s0.fork()?;
        let orig_free = pool.num_free();
        let s0_before = pool.gather_layer(0, &s0)?.0.to_bits()?;
        let s1_before = pool.gather_layer(0, &s1)?.0.to_bits()?;

        let q = Array::from_slice(&vec![0.5f32; h * 2 * hd], &[1, h, 2, hd], dev)?;
        let k_new = Array::from_slice(&vec![1.5f32; hkv * 2 * hd], &[1, hkv, 2, hd], dev)?;
        let v_new = Array::from_slice(&vec![-1.25f32; hkv * 2 * hd], &[1, hkv, 2, hd], dev)?;

        // 1. Mid-loop eval of layer 0 followed by rollback (tx dropped uncommitted) leaves
        // shared CoW blocks and allocator free count intact.
        {
            let mut seqs = [&mut s0];
            let mut tx = pool.begin_batch_append(&mut seqs, &[2])?;
            let outs0 = tx.write_and_attend_layer(
                0,
                &[SlotQkv { q: &q, k: &k_new, v: &v_new }],
                scale,
                AttnImpl::Exact,
                ExecMode::Exact,
            )?;
            // Eager mid-loop eval (as MoeOffloadStore::eval_layer does).
            crate::eval(&[&outs0[0]])?;
            // Simulate a later layer returning Err and dropping tx uncommitted.
        }
        assert_eq!(pool.num_free(), orig_free, "{dev:?}: rollback must release CoW/tail blocks");
        assert_eq!(s0.len(), 6);
        assert_eq!(pool.gather_layer(0, &s0)?.0.to_bits()?, s0_before);
        assert_eq!(pool.gather_layer(0, &s1)?.0.to_bits()?, s1_before);

        // 2. Mid-loop eval of layer 0 followed by layer 1 write + commit succeeds cleanly.
        {
            let mut seqs = [&mut s0, &mut s1];
            let mut tx = pool.begin_batch_append(&mut seqs, &[2, 2])?;
            let outs0 = tx.write_and_attend_layer(
                0,
                &[SlotQkv { q: &q, k: &k_new, v: &v_new }, SlotQkv { q: &q, k: &k_new, v: &v_new }],
                scale,
                AttnImpl::Exact,
                ExecMode::Exact,
            )?;
            crate::eval(&[&outs0[0], &outs0[1]])?;
            let outs1 = tx.write_and_attend_layer(
                1,
                &[SlotQkv { q: &q, k: &k_new, v: &v_new }, SlotQkv { q: &q, k: &k_new, v: &v_new }],
                scale,
                AttnImpl::Exact,
                ExecMode::Exact,
            )?;
            let refs: Vec<&Array> = outs1.iter().collect();
            tx.commit_with_roots(&refs)?;
        }
        assert_eq!(s0.len(), 8);
        assert_eq!(s1.len(), 8);
    }
    Ok(())
}
