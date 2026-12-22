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
            let max_diff = gk1_f.iter().zip(&k_f).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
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
