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
