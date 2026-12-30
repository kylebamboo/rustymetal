use super::*;
use crate::kvcache::PagedKvPool;
use crate::linear::LinearState;
use crate::{Array, Device, Dtype};

#[test]
fn paged_radix_salting_isolates_full_blocks_partial_tails_and_history() -> crate::Result<()> {
    use crate::serve::radix::namespace::test_namespaces;

    let mut pool = PagedKvPool::new(1, 16, 1, 2, 8, Dtype::F32, Device::Cpu)?;
    let tokens = [10, 20, 30, 40, 50];
    let namespaces = test_namespaces();
    let mut cache = PagedRadixCache::new(1, Some(namespaces.len()));
    for (i, ns) in namespaces.iter().enumerate() {
        let mut seq = pool.new_seq();
        let plane = Array::from_slice(&[i as f32; 40], &[1, 1, 5, 8], Device::Cpu)?;
        let mut tx = pool.begin_append(&mut seq, 5)?;
        tx.write_layer(0, &plane, &plane)?;
        tx.commit()?;
        cache.insert(tokens.to_vec(), seq, i as u64, ns);
        cache.record_prompt(tokens.to_vec(), ns);
        for other in &namespaces[i + 1..] {
            assert_eq!(cache.best_prefix_len(&tokens, 5, other), 0);
            assert_eq!(cache.best_lcp(&tokens, 5, 1, other), 0);
        }
    }
    for (i, ns) in namespaces.iter().enumerate() {
        let (n, hit) = cache.lookup_fork(&[10, 20, 30, 99, 50], 5, 10, ns).unwrap();
        assert_eq!(n, 3);
        assert_eq!(hit.blocks(), &cache.entries[i].seq.blocks()[..2]);
        assert_eq!(cache.best_prefix_len(&tokens, 5, ns), 5);
    }
    let mut limited = PagedRadixCache::new(1, Some(1));
    limited.insert(
        tokens.to_vec(),
        cache.entries[0].seq.fork()?,
        0,
        &namespaces[0],
    );
    limited.insert(
        tokens.to_vec(),
        cache.entries[1].seq.fork()?,
        1,
        &namespaces[1],
    );
    assert_eq!(limited.best_prefix_len(&tokens, 5, &namespaces[0]), 5);
    assert_eq!(limited.best_prefix_len(&tokens, 5, &namespaces[1]), 0);
    assert_eq!(cache.entries.len(), namespaces.len());
    assert_ne!(cache.entries[0].block_keys, cache.entries[1].block_keys);
    Ok(())
}

#[test]
fn paged_radix_recurrent_seq_only_hits_exact_anchor() {
    let mut pool = PagedKvPool::new(1, 4, 1, 4, 8, Dtype::F32, Device::Cpu).unwrap();
    let mut seq = pool.new_seq();
    let k = Array::from_slice(&[0.1f32; 32], &[1, 1, 4, 8], Device::Cpu).unwrap();
    let v = Array::from_slice(&[0.2f32; 32], &[1, 1, 4, 8], Device::Cpu).unwrap();
    {
        let mut tx = pool.begin_append(&mut seq, 4).unwrap();
        tx.write_layer(0, &k, &v).unwrap();
        tx.commit().unwrap();
    }
    let conv = Array::from_slice(&[1.0f32; 8], &[1, 2, 4], Device::Cpu).unwrap();
    let s = Array::from_slice(&[2.0f32; 4], &[1, 1, 2, 2], Device::Cpu).unwrap();
    crate::eval(&[&conv, &s]).unwrap();
    let conv_bits = conv.to_bits().unwrap();
    let s_bits = s.to_bits().unwrap();
    seq.linear = Some(vec![Some(LinearState { conv, s })]);

    let lora = PrefixNamespace::default();
    let mut radix = PagedRadixCache::new(2, Some(4));
    radix.insert(vec![10, 20, 30, 40], seq, 1, &lora);

    // Partial prefix (len 2 or 3 < 4) must NOT hit or fork recurrent state.
    assert_eq!(radix.best_prefix_len(&[10, 20, 99, 100], 3, &lora), 0);
    assert!(radix.lookup_fork(&[10, 20, 30, 99], 3, 2, &lora).is_none());
    assert!(radix.weak_prefix(&[10, 20], &lora).is_none());

    // Exact anchor hit (len == 4 <= max_reuse) forks cleanly with identical LinearState.
    assert_eq!(radix.best_prefix_len(&[10, 20, 30, 40, 50], 4, &lora), 4);
    assert!(radix.weak_prefix(&[10, 20, 30, 40], &lora).is_some());
    let (matched, forked) = radix
        .lookup_fork(&[10, 20, 30, 40, 50], 4, 3, &lora)
        .unwrap();
    assert_eq!(matched, 4);
    assert!(forked.has_recurrent_state());
    let st = forked.linear_state(0).unwrap();
    assert_eq!(st.conv.to_bits().unwrap(), conv_bits);
    assert_eq!(st.s.to_bits().unwrap(), s_bits);
}

#[test]
fn paged_radix_swa_seq_only_hits_exact_anchor() {
    let mut pool = PagedKvPool::new(1, 4, 1, 4, 8, Dtype::F32, Device::Cpu).unwrap();
    let mut seq = pool.new_seq();
    let k = Array::from_slice(&[0.1f32; 32], &[1, 1, 4, 8], Device::Cpu).unwrap();
    let v = Array::from_slice(&[0.2f32; 32], &[1, 1, 4, 8], Device::Cpu).unwrap();
    {
        let mut tx = pool.begin_append(&mut seq, 4).unwrap();
        tx.write_layer(0, &k, &v).unwrap();
        tx.commit().unwrap();
    }
    let sk = Array::from_slice(&[0.3f32; 32], &[1, 1, 4, 8], Device::Cpu).unwrap();
    let sv = Array::from_slice(&[0.4f32; 32], &[1, 1, 4, 8], Device::Cpu).unwrap();
    crate::eval(&[&sk, &sv]).unwrap();
    let (sk_bits, sv_bits) = (sk.to_bits().unwrap(), sv.to_bits().unwrap());
    seq.swa = Some(vec![crate::kvcache::SwaRingSlot {
        model_layer: 0,
        window: 4,
        ring: 16,
        hkv: 1,
        head_dim: 8,
        k: Some(sk),
        v: Some(sv),
    }]);

    let lora = PrefixNamespace::default();
    let mut radix = PagedRadixCache::new(2, Some(4));
    radix.insert(vec![10, 20, 30, 40], seq, 1, &lora);

    // Partial prefix (len 2 or 3 < 4) must NOT hit or fork an SWA radix entry.
    assert_eq!(radix.best_prefix_len(&[10, 20, 99, 100], 3, &lora), 0);
    assert!(radix.lookup_fork(&[10, 20, 30, 99], 3, 2, &lora).is_none());
    assert!(radix.weak_prefix(&[10, 20], &lora).is_none());

    // Exact anchor hit (len == 4) forks cleanly with identical SWA ring buffers.
    assert_eq!(radix.best_prefix_len(&[10, 20, 30, 40, 50], 4, &lora), 4);
    assert!(radix.weak_prefix(&[10, 20, 30, 40], &lora).is_some());
    let (matched, forked) = radix
        .lookup_fork(&[10, 20, 30, 40, 50], 4, 3, &lora)
        .unwrap();
    assert_eq!(matched, 4);
    assert!(forked.has_swa_rings());
    let (fk, fv) = forked.swa_rings()[0].stores().unwrap();
    assert_eq!(fk.to_bits().unwrap(), sk_bits);
    assert_eq!(fv.to_bits().unwrap(), sv_bits);
}
