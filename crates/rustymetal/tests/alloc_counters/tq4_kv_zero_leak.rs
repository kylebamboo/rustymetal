#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Process-isolated zero-leak proof for TQ4 `PagedKvPool` and `KvCache`: verifies strict
//! `owned_bytes() == 0` after `Drop` + `clear_cache()` without interference from parallel tests.

use rustymetal::alloc::{clear_cache, owned_bytes};
use rustymetal::kvcache::{KvQuant, PagedKvPool};
use rustymetal::{Array, AttnImpl, Device, Dtype, ExecMode, Result};

#[test]
fn tq4_paged_pool_owned_bytes_returns_to_zero() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    clear_cache();
    assert_eq!(owned_bytes(), 0);
    {
        let (layers, num_blocks, h, hkv, bs, hd) = (3usize, 8usize, 4usize, 2usize, 4usize, 64usize);
        let mut pool = PagedKvPool::new_with_config(
            layers,
            num_blocks,
            hkv,
            bs,
            hd,
            Dtype::BF16,
            Device::Gpu,
            Some(KvQuant::Tq4),
            true,
        )?;
        let mut s0 = pool.new_seq();
        let k = Array::from_slice(&vec![0.25f32; hkv * 6 * hd], &[1, hkv, 6, hd], Device::Gpu)?
            .try_astype(Dtype::BF16)?;
        let v = Array::from_slice(&vec![-0.5f32; hkv * 6 * hd], &[1, hkv, 6, hd], Device::Gpu)?
            .try_astype(Dtype::BF16)?;
        {
            let mut tx = pool.begin_append(&mut s0, 6)?;
            for l in 0..layers {
                tx.write_layer(l, &k, &v)?;
            }
            tx.commit()?;
        }
        let s1 = s0.fork()?;
        let q = Array::from_slice(&vec![0.1f32; h * hd], &[1, h, 1, hd], Device::Gpu)?
            .try_astype(Dtype::BF16)?;
        let _ = pool.try_attention_layer(1, &s1, &q, 0.125, 5, AttnImpl::Exact)?.to_bits()?;
        let _ = pool.try_attention_layer_with_mode(1, &s1, &q, 0.125, 5, AttnImpl::Flash, ExecMode::Fast)?.to_bits()?;
        drop(s1);
        drop(s0);
        assert_eq!(pool.num_free(), num_blocks);
    }
    clear_cache();
    assert_eq!(owned_bytes(), 0, "process-wide owned_bytes() must be 0 after TQ4 pool drop");
    Ok(())
}
