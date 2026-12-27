//! Slice 1 (`paged-kv-core`) proofs: exact 0-ULP block-table attention, batched ragged decode,
//! bounded live bytes (no full-pool copy), RAII Drop / rollback, and all 8 pinned refusal strings.

use super::{ALLOC_GATE, TmpPath, det_vec, tiny_gqa_model, write_tiny_qwen4_gguf};
use rustymetal::kvcache::{KvCacheConfig, KvLayout, KvQuant, PagedKvPool, PagedSeq};
use rustymetal::{Array, AttnImpl, Device, Dtype, Error, Result};

fn append_all_layers(pool: &mut PagedKvPool, seq: &mut PagedSeq, ks: &[Array], vs: &[Array]) -> Result<()> {
    let t = ks[0].shape()[2];
    let layers = pool.layers();
    let mut tx = pool.begin_append(seq, t)?;
    for l in 0..layers {
        tx.write_layer(l, &ks[l], &vs[l])?;
    }
    tx.commit()
}

/// T1: Exact block-table attention (`Prim::KvAttentionPaged`) matches contiguous `try_kv_attention`
/// 0-ULP (`to_bits()`) and GPU == CPU across all dtypes (including 16-bit stores under F32 q),
/// permuted multi-block IDs, CoW fork + partial-block append, and NaN-poisoned stale tail rows.
#[test]
fn paged_attention_0ulp_gpu_cpu_permuted_cow_and_nan_tail() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    let (layers, num_blocks, h, hkv, bs, hd) = (2usize, 12, 4, 2, 4, 16);
    let scale = 1.0f32 / (hd as f32).sqrt();
    let dtypes = [
        (Dtype::F32, Dtype::F32),
        (Dtype::F16, Dtype::F16),
        (Dtype::BF16, Dtype::BF16),
        (Dtype::F32, Dtype::F16),
        (Dtype::F32, Dtype::BF16),
    ];

    for (q_dt, kv_dt) in dtypes {
        let mut results = Vec::new();
        for dev in [Device::Gpu, Device::Cpu] {
            let mut pool = PagedKvPool::new(layers, num_blocks, hkv, bs, hd, kv_dt, dev)?;

            // Poison every physical block with NaN via temporary sequences, then drop them in
            // alternating order so subsequent allocations receive permuted IDs with NaN tails.
            let nan_k = vec![Array::from_slice(&vec![f32::NAN; hkv * bs * hd], &[1, hkv, bs, hd], dev)?.try_astype(kv_dt)?; layers];
            let nan_v = vec![Array::from_slice(&vec![f32::NAN; hkv * bs * hd], &[1, hkv, bs, hd], dev)?.try_astype(kv_dt)?; layers];
            let mut poison_seqs = Vec::new();
            for _ in 0..6 {
                let mut s = pool.new_seq();
                append_all_layers(&mut pool, &mut s, &nan_k, &nan_v)?;
                poison_seqs.push(s);
            }
            // Drop alternating blocks first so the free stack is permuted (not 0, 1, 2, ...).
            let mut kept = Vec::new();
            for (idx, s) in poison_seqs.into_iter().enumerate() {
                if idx % 2 == 0 {
                    drop(s);
                } else {
                    kept.push(s);
                }
            }
            drop(kept);
            assert_eq!(pool.num_free(), num_blocks);

            // Append 6 tokens (1 full block + 2 in partial tail; slots 2..4 stay NaN!), fork, then
            // append 5 more to `seq_a` (CoW fork on partial tail + new partial tail block -> 11 tokens).
            let k1_v = det_vec(101, hkv * 6 * hd, 0.5);
            let v1_v = det_vec(102, hkv * 6 * hd, 0.5);
            let k2_v = det_vec(103, hkv * 5 * hd, 0.5);
            let v2_v = det_vec(104, hkv * 5 * hd, 0.5);
            let k1 = Array::from_slice(&k1_v, &[1, hkv, 6, hd], dev)?.try_astype(kv_dt)?;
            let v1 = Array::from_slice(&v1_v, &[1, hkv, 6, hd], dev)?.try_astype(kv_dt)?;
            let k2 = Array::from_slice(&k2_v, &[1, hkv, 5, hd], dev)?.try_astype(kv_dt)?;
            let v2 = Array::from_slice(&v2_v, &[1, hkv, 5, hd], dev)?.try_astype(kv_dt)?;

            let mut base = pool.new_seq();
            append_all_layers(&mut pool, &mut base, &[k1.clone(), k1.clone()], &[v1.clone(), v1.clone()])?;
            let mut seq_a = base.fork()?;
            let seq_b = base.fork()?;
            drop(base);
            append_all_layers(&mut pool, &mut seq_a, &[k2.clone(), k2.clone()], &[v2.clone(), v2.clone()])?;
            assert_ne!(seq_a.blocks(), &[0u32, 1, 2], "expected permuted physical block IDs");

            // Check both multi-row (Tq = 3 at offset 8) and decode (Tq = 1 at offset 10) on seq_a,
            // plus decode on untouched sibling seq_b (Tq = 1 at offset 5).
            let k_full_a = Array::try_concatenate(&[&k1, &k2], 2)?;
            let v_full_a = Array::try_concatenate(&[&v1, &v2], 2)?;
            let q_multi = Array::from_slice(&det_vec(105, h * 3 * hd, 0.5), &[1, h, 3, hd], dev)?.try_astype(q_dt)?;
            let q_dec = Array::from_slice(&det_vec(106, h * hd, 0.5), &[1, h, 1, hd], dev)?.try_astype(q_dt)?;

            let got_multi = pool.try_attention_layer(1, &seq_a, &q_multi, scale, 8, AttnImpl::Exact)?.to_bits()?;
            let want_multi = Array::try_kv_attention(&q_multi, &k_full_a, &v_full_a, scale, 8, KvLayout::FULL, None)?.to_bits()?;
            assert_eq!(got_multi, want_multi, "multi-row paged != contiguous ({q_dt:?}/{kv_dt:?} on {dev:?})");

            let got_dec = pool.try_attention_layer(1, &seq_a, &q_dec, scale, 10, AttnImpl::Exact)?.to_bits()?;
            let want_dec = Array::try_kv_attention(&q_dec, &k_full_a, &v_full_a, scale, 10, KvLayout::FULL, None)?.to_bits()?;
            assert_eq!(got_dec, want_dec, "decode paged != contiguous ({q_dt:?}/{kv_dt:?} on {dev:?})");

            let got_b = pool.try_attention_layer(0, &seq_b, &q_dec, scale, 5, AttnImpl::Exact)?.to_bits()?;
            let want_b = Array::try_kv_attention(&q_dec, &k1, &v1, scale, 5, KvLayout::FULL, None)?.to_bits()?;
            assert_eq!(got_b, want_b, "sibling paged != contiguous ({q_dt:?}/{kv_dt:?} on {dev:?})");

            let mut out = got_multi;
            out.extend(got_dec);
            out.extend(got_b);
            results.push(out);
        }
        assert_eq!(results[0], results[1], "paged attention GPU != CPU ({q_dt:?}/{kv_dt:?})");
    }
    Ok(())
}

/// T2: In-pool batched decode exit-test-E (forked prefix, ragged lengths, `B = 4` batched ==
/// each alone, 0-ULP GPU == CPU).
#[test]
fn paged_batched_decode_exit_test_e_forked_ragged_0ulp() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    let (layers, num_blocks, h, hkv, bs, hd) = (2usize, 32, 4, 2, 4, 16);
    let scale = 1.0f32 / (hd as f32).sqrt();
    let ragged_add = [1usize, 5, 2, 7]; // final lengths: [7, 11, 8, 13]

    let run = |dev: Device| -> Result<Vec<u32>> {
        let mut pool = PagedKvPool::new(layers, num_blocks, hkv, bs, hd, Dtype::F16, dev)?;
        let kp = Array::from_slice(&det_vec(201, hkv * 6 * hd, 0.4), &[1, hkv, 6, hd], dev)?.try_astype(Dtype::F16)?;
        let vp = Array::from_slice(&det_vec(202, hkv * 6 * hd, 0.4), &[1, hkv, 6, hd], dev)?.try_astype(Dtype::F16)?;
        let mut root = pool.new_seq();
        append_all_layers(&mut pool, &mut root, &[kp.clone(), kp.clone()], &[vp.clone(), vp.clone()])?;

        let mut seqs: Vec<PagedSeq> = (0..4).map(|_| root.fork()).collect::<Result<_>>()?;
        drop(root);
        for (s, &t_add) in ragged_add.iter().enumerate() {
            let ks = Array::from_slice(&det_vec(210 + s as u64 * 2, hkv * t_add * hd, 0.4), &[1, hkv, t_add, hd], dev)?
                .try_astype(Dtype::F16)?;
            let vs = Array::from_slice(&det_vec(211 + s as u64 * 2, hkv * t_add * hd, 0.4), &[1, hkv, t_add, hd], dev)?
                .try_astype(Dtype::F16)?;
            append_all_layers(&mut pool, &mut seqs[s], &[ks.clone(), ks.clone()], &[vs.clone(), vs.clone()])?;
        }

        let q_batch = Array::from_slice(&det_vec(250, 4 * h * hd, 0.4), &[4, h, 1, hd], dev)?.try_astype(Dtype::F16)?;
        let offsets: Vec<u32> = seqs.iter().map(|s| (s.len() - 1) as u32).collect();
        let s_refs: Vec<&PagedSeq> = seqs.iter().collect();
        let batched = pool.try_attention_layer_batch(1, &s_refs, &q_batch, scale, &offsets, AttnImpl::Exact)?;
        let batched_bits = batched.to_bits()?;

        let mut solo_rows = Vec::with_capacity(4);
        for s in 0..4 {
            let qs = q_batch.try_slice(0, s, s + 1)?;
            solo_rows.push(pool.try_attention_layer(1, &seqs[s], &qs, scale, offsets[s], AttnImpl::Exact)?);
        }
        let solo_refs: Vec<&Array> = solo_rows.iter().collect();
        let solo_bits = Array::try_concatenate(&solo_refs, 0)?.to_bits()?;
        assert_eq!(batched_bits, solo_bits, "B=4 ragged paged decode != solo on {dev:?}");
        Ok(batched_bits)
    };

    assert_eq!(run(Device::Gpu)?, run(Device::Cpu)?, "B=4 ragged paged decode GPU != CPU");
    Ok(())
}

/// T3: `alloc::live_bytes()` delta over 64 decode steps + CoW fork on a 64-block pool is
/// `< 4 * single_block_bytes` (proving zero full-pool copy on GPU).
#[test]
fn paged_kv_no_full_pool_copy_live_bytes_bounded() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.write().unwrap_or_else(|e| e.into_inner());
    rustymetal::alloc::clear_cache();
    let (layers, num_blocks, hkv, bs, hd) = (2usize, 64, 2, 256, 64);
    let mut pool = PagedKvPool::new(layers, num_blocks, hkv, bs, hd, Dtype::F32, Device::Gpu)?;
    let block_bytes = pool.single_block_bytes();
    assert_eq!(pool.bytes(), num_blocks * block_bytes);
    assert_eq!(pool.num_blocks(), num_blocks);
    assert_eq!(pool.used_blocks(), 0);

    // Prefill 4 tokens, fork for CoW, then measure live_bytes delta across 64 decode steps.
    let k0 = Array::from_slice(&vec![0.1f32; hkv * 4 * hd], &[1, hkv, 4, hd], Device::Gpu)?;
    let v0 = Array::from_slice(&vec![0.2f32; hkv * 4 * hd], &[1, hkv, 4, hd], Device::Gpu)?;
    let mut seq_a = pool.new_seq();
    append_all_layers(&mut pool, &mut seq_a, &[k0.clone(), k0], &[v0.clone(), v0])?;
    let mut seq_b = seq_a.fork()?;
    let k_step = Array::from_slice(&vec![0.3f32; hkv * hd], &[1, hkv, 1, hd], Device::Gpu)?;
    let v_step = Array::from_slice(&vec![0.4f32; hkv * hd], &[1, hkv, 1, hd], Device::Gpu)?;
    rustymetal::eval(&[&k_step, &v_step])?;

    let base_live = rustymetal::alloc::live_bytes();
    let mut max_delta = 0usize;
    for _ in 0..64 {
        append_all_layers(&mut pool, &mut seq_a, &[k_step.clone(), k_step.clone()], &[v_step.clone(), v_step.clone()])?;
        let d = (rustymetal::alloc::live_bytes() - base_live).unsigned_abs();
        max_delta = max_delta.max(d);
    }
    append_all_layers(&mut pool, &mut seq_b, &[k_step.clone(), k_step], &[v_step.clone(), v_step])?;
    let end_delta = (rustymetal::alloc::live_bytes() - base_live).unsigned_abs();
    max_delta = max_delta.max(end_delta);
    assert!(
        max_delta < 4 * block_bytes,
        "live_bytes delta {max_delta} >= 4 * single_block_bytes ({}) — full-pool copy suspected",
        4 * block_bytes
    );
    Ok(())
}

/// T4: RAII Drop leak-freedom (`catch_unwind` + pool drop), `truncate`/`fork_prefix` invariants,
/// and mid-`PagedWriteTx` layer-1 failure rollback.
#[test]
fn paged_kv_raii_drop_truncate_fork_prefix_and_rollback() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.write().unwrap_or_else(|e| e.into_inner());
    rustymetal::alloc::clear_cache();
    let baseline_live = rustymetal::alloc::live_bytes();

    {
        let (layers, num_blocks, hkv, bs, hd) = (2usize, 16, 2, 4, 8);
        let mut pool = PagedKvPool::new(layers, num_blocks, hkv, bs, hd, Dtype::F32, Device::Gpu)?;
        let k6 = Array::from_slice(&det_vec(301, hkv * 6 * hd, 0.5), &[1, hkv, 6, hd], Device::Gpu)?;
        let v6 = Array::from_slice(&det_vec(302, hkv * 6 * hd, 0.5), &[1, hkv, 6, hd], Device::Gpu)?;

        // 1. Panic while holding a PagedSeq must automatically return every block via Drop.
        let mut s_panic = pool.new_seq();
        append_all_layers(&mut pool, &mut s_panic, &[k6.clone(), k6.clone()], &[v6.clone(), v6.clone()])?;
        assert_eq!(pool.used_blocks(), 2);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _owned = s_panic;
            panic!("simulated request unwind");
        }));
        assert!(res.is_err());
        assert_eq!(pool.num_free(), num_blocks, "Drop on unwind leaked blocks");
        assert_eq!(pool.used_blocks(), 0);

        // 2. `fork_prefix` and `truncate` invariants + block release.
        let mut seq = pool.new_seq();
        append_all_layers(&mut pool, &mut seq, &[k6.clone(), k6.clone()], &[v6.clone(), v6.clone()])?;
        let pref = seq.fork_prefix(4)?;
        assert_eq!(pref.len(), 4);
        assert_eq!(pref.blocks().len(), 1);
        assert_eq!(pool.refcount(seq.blocks()[0]), 2);
        assert_eq!(pool.refcount(seq.blocks()[1]), 1);
        seq.truncate(3)?;
        assert_eq!(seq.len(), 3);
        assert_eq!(seq.blocks().len(), 1);
        assert_eq!(pool.used_blocks(), 1, "trailing block must be freed on truncate");
        drop(pref);
        assert_eq!(pool.refcount(seq.blocks()[0]), 1);
        seq.truncate(0)?;
        assert_eq!(pool.num_free(), num_blocks);

        // 3. Mid-`PagedWriteTx` layer-1 failure rolls back `seq` and frees only newly allocated blocks.
        append_all_layers(&mut pool, &mut seq, &[k6.clone(), k6.clone()], &[v6.clone(), v6.clone()])?;
        let sibling = seq.fork()?;
        let orig_blocks = seq.blocks().to_vec();
        let orig_free = pool.num_free();
        let sib_bits = pool.gather_layer(0, &sibling)?.0.to_bits()?;
        let seq_bits = pool.gather_layer(0, &seq)?.0.to_bits()?;
        let k3 = Array::from_slice(&det_vec(303, hkv * 3 * hd, 0.5), &[1, hkv, 3, hd], Device::Gpu)?;
        let v3 = Array::from_slice(&det_vec(304, hkv * 3 * hd, 0.5), &[1, hkv, 3, hd], Device::Gpu)?;
        let bad_k = Array::from_slice(&det_vec(305, hkv * 2 * hd, 0.5), &[1, hkv, 2, hd], Device::Gpu)?;
        {
            let mut tx = pool.begin_append(&mut seq, 3)?;
            assert!(tx.pool().num_free() < orig_free, "CoW + tail blocks allocated before commit");
            tx.write_layer(0, &k3, &v3)?;
            assert!(tx.write_layer(1, &bad_k, &v3).is_err(), "shape mismatch must fail layer 1");
        }
        assert_eq!(seq.len(), 6);
        assert_eq!(seq.blocks(), orig_blocks.as_slice());
        assert_eq!(pool.num_free(), orig_free, "rollback must free newly allocated CoW+tail blocks");
        assert_eq!(pool.refcount(orig_blocks[1]), 2, "old CoW block must stay retained");
        assert_eq!(pool.gather_layer(0, &sibling)?.0.to_bits()?, sib_bits);
        assert_eq!(pool.gather_layer(0, &seq)?.0.to_bits()?, seq_bits);
    }

    rustymetal::alloc::clear_cache();
    assert_eq!(rustymetal::alloc::live_bytes(), baseline_live, "dropping PagedKvPool leaked GPU bytes");
    Ok(())
}

/// T5: Lock all 8 pinned `Error::Unsupported` / `Error::InvalidArgument` strings verbatim.
#[test]
fn paged_kv_refusals_lock_all_pinned_strings() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    // 1. Recurrent model refusal.
    let path = TmpPath::new("rustymetal-qwen4", "paged-refusal.gguf");
    write_tiny_qwen4_gguf(&path)?;
    let qwen4 = rustymetal::gguf::Gguf::open(&path, Device::Cpu)?.load_model()?;
    let _ = std::fs::remove_file(&path);
    match PagedKvPool::check_eligible(&qwen4, &KvCacheConfig::default()) {
        Err(Error::Unsupported(m)) => assert_eq!(m, "paged_kv: model has recurrent state; paged KV is not supported"),
        other => panic!("expected recurrent-state Unsupported, got {other:?}"),
    }

    // 2. Non-full / quantised KV config and non-full-causal model architecture refusals.
    let gqa = tiny_gqa_model(Device::Cpu)?;
    for bad_cfg in [
        KvCacheConfig { window: Some(16), ..Default::default() },
        KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() },
    ] {
        match PagedKvPool::check_eligible(&gqa, &bad_cfg) {
            Err(Error::Unsupported(m)) => assert_eq!(m, "paged_kv: only full-mode non-quantised KV is supported"),
            other => panic!("expected non-full Unsupported, got {other:?}"),
        }
    }
    let mut swa_model = tiny_gqa_model(Device::Cpu)?;
    swa_model.config.sliding_window = Some(16);
    match PagedKvPool::check_eligible(&swa_model, &KvCacheConfig::default()) {
        Err(Error::Unsupported(m)) => assert_eq!(m, "paged_kv: only full-mode non-quantised KV is supported"),
        other => panic!("expected sliding_window Unsupported, got {other:?}"),
    }
    let mut go_model = tiny_gqa_model(Device::Cpu)?;
    go_model.gpt_oss = Some(Box::new(rustymetal::gpt_oss::GptOssExtra {
        config: rustymetal::gpt_oss::GptOssConfig {
            sliding_window: 128,
            is_swa: vec![],
            num_experts: 4,
            num_experts_per_tok: 2,
            expert_intermediate_size: 32,
        },
        layers: vec![],
    }));
    match PagedKvPool::check_eligible(&go_model, &KvCacheConfig::default()) {
        Err(Error::Unsupported(m)) => assert_eq!(m, "paged_kv: only full-mode non-quantised KV is supported"),
        other => panic!("expected gpt_oss Unsupported, got {other:?}"),
    }

    // 3. `AttnImpl::Flash` works for `D <= 512` and fails closed for `D > 512`.
    let (layers, num_blocks, h, hkv, bs, hd) = (2usize, 8, 4, 2, 4, 8);
    let mut pool = PagedKvPool::new(layers, num_blocks, hkv, bs, hd, Dtype::F32, Device::Cpu)?;
    let mut seq = pool.new_seq();
    let k4 = Array::from_slice(&vec![0.1f32; hkv * 4 * hd], &[1, hkv, 4, hd], Device::Cpu)?;
    let v4 = Array::from_slice(&vec![0.2f32; hkv * 4 * hd], &[1, hkv, 4, hd], Device::Cpu)?;
    append_all_layers(&mut pool, &mut seq, &[k4.clone(), k4], &[v4.clone(), v4])?;
    let q = Array::from_slice(&vec![0.1f32; h * hd], &[1, h, 1, hd], Device::Cpu)?;
    assert_eq!(pool.try_attention_layer(0, &seq, &q, 0.25, 3, AttnImpl::Flash)?.shape(), &[1, h, 1, hd]);
    let pool_wide = PagedKvPool::new(1, 2, 1, 4, 576, Dtype::F32, Device::Cpu)?;
    let seq_wide = pool_wide.new_seq();
    let q_wide = Array::from_slice(&vec![0.1f32; 576], &[1, 1, 1, 576], Device::Cpu)?;
    match pool_wide.try_attention_layer(0, &seq_wide, &q_wide, 0.25, 0, AttnImpl::Flash) {
        Err(Error::Unsupported(m)) => assert_eq!(m, "paged_kv: --attn flash requires head_dim <= 512 (got 576)"),
        other => panic!("expected Flash D>512 Unsupported, got {other:?}"),
    }

    // 4. `seq.len` exceeding `blocks * block_size`.
    let bt_short = Array::from_indices(&[0u32], &[1, 1], Device::Cpu)?;
    let sl_over = Array::from_indices(&[5u32], &[1], Device::Cpu)?;
    let off = Array::from_indices(&[0u32], &[1], Device::Cpu)?;
    match Array::try_kv_attention_paged(&q, pool.k_pool(0)?, pool.v_pool(0)?, &bt_short, &sl_over, &off, 0.25, bs) {
        Err(Error::InvalidArgument(m)) => assert_eq!(m, "paged_kv: seq.len 5 exceeds blocks*block_size 4"),
        other => panic!("expected seq.len InvalidArgument, got {other:?}"),
    }

    // 5. Out-of-bounds `block_table[s][b]`.
    let bt_oob = Array::from_indices(&[9u32], &[1, 1], Device::Cpu)?;
    let sl_ok = Array::from_indices(&[4u32], &[1], Device::Cpu)?;
    match Array::try_kv_attention_paged(&q, pool.k_pool(0)?, pool.v_pool(0)?, &bt_oob, &sl_ok, &off, 0.25, bs) {
        Err(Error::InvalidArgument(m)) => {
            assert_eq!(m, "PagedAttention: block_table[0][0] = 9 out of bounds (num_blocks=8)");
        }
        other => panic!("expected block_table OOB InvalidArgument, got {other:?}"),
    }

    // 6. Write to shared or freed block.
    let _fork = seq.fork()?;
    let shared_phys = seq.blocks()[0];
    match pool.check_writable_block(shared_phys) {
        Err(Error::InvalidArgument(m)) => {
            assert_eq!(m, format!("PagedKvPool: write to shared or freed block {shared_phys} (refcount=2)"));
        }
        other => panic!("expected shared-block InvalidArgument, got {other:?}"),
    }
    let freed_phys = 7u32;
    match pool.check_writable_block(freed_phys) {
        Err(Error::InvalidArgument(m)) => {
            assert_eq!(m, format!("PagedKvPool: write to shared or freed block {freed_phys} (refcount=0)"));
        }
        other => panic!("expected freed-block InvalidArgument, got {other:?}"),
    }

    // 7. `truncate` past `seq.len`.
    match seq.truncate(5) {
        Err(Error::InvalidArgument(m)) => assert_eq!(m, "truncate: new_len 5 exceeds seq.len 4"),
        other => panic!("expected truncate InvalidArgument, got {other:?}"),
    }

    // 8. `fork_prefix` past `seq.len`.
    match seq.fork_prefix(5) {
        Err(Error::InvalidArgument(m)) => assert_eq!(m, "fork_prefix: prefix_len 5 exceeds seq.len 4"),
        other => panic!("expected fork_prefix InvalidArgument, got {other:?}"),
    }
    Ok(())
}

/// Holding a lazy `try_attention_layer` or cloned `pool.k_pool(0)` across `PagedWriteTx::commit()`
/// fails closed without in-place pool corruption, rolls back newly allocated CoW/tail blocks, and
/// leaves `seq` and sibling bits 0-ULP intact on GPU and CPU.
#[test]
fn paged_write_tx_refuses_live_pool_aliases_and_rolls_back() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    const EXPECTED: &str =
        "PagedWriteTx: cannot mutate pool in place while external references to k_pool/v_pool are live";
    let (layers, num_blocks, h, hkv, bs, hd) = (2usize, 12, 4, 2, 4, 8);

    for dev in [Device::Gpu, Device::Cpu] {
        let mut pool = PagedKvPool::new(layers, num_blocks, hkv, bs, hd, Dtype::F32, dev)?;
        let k0 = Array::from_slice(&det_vec(401, hkv * 6 * hd, 0.5), &[1, hkv, 6, hd], dev)?;
        let v0 = Array::from_slice(&det_vec(402, hkv * 6 * hd, 0.5), &[1, hkv, 6, hd], dev)?;
        let mut seq = pool.new_seq();
        append_all_layers(&mut pool, &mut seq, &[k0.clone(), k0], &[v0.clone(), v0])?;
        let sibling = seq.fork()?;

        let orig_free = pool.num_free();
        let orig_blocks = seq.blocks().to_vec();
        let seq_bits = pool.gather_layer(1, &seq)?.0.to_bits()?;
        let sib_bits = pool.gather_layer(1, &sibling)?.0.to_bits()?;

        let k_add = Array::from_slice(&det_vec(403, hkv * 3 * hd, 0.5), &[1, hkv, 3, hd], dev)?;
        let v_add = Array::from_slice(&det_vec(404, hkv * 3 * hd, 0.5), &[1, hkv, 3, hd], dev)?;
        let q = Array::from_slice(&det_vec(405, h * hd, 0.5), &[1, h, 1, hd], dev)?;
        let want_attn = pool.try_attention_layer(0, &seq, &q, 0.25, 5, AttnImpl::Exact)?.to_bits()?;

        // 1. Unevaluated `try_attention_layer` holding `k_pool`/`v_pool` across `tx.commit()`.
        let lazy_attn = pool.try_attention_layer(0, &seq, &q, 0.25, 5, AttnImpl::Exact)?;
        {
            let mut tx = pool.begin_append(&mut seq, 3)?;
            for l in 0..layers {
                tx.write_layer(l, &k_add, &v_add)?;
            }
            match tx.commit() {
                Err(Error::InvalidArgument(m)) => assert_eq!(m, EXPECTED),
                other => panic!("expected live-alias InvalidArgument on {dev:?}, got {other:?}"),
            }
        }
        assert_eq!(pool.num_free(), orig_free, "rollback must restore num_free on {dev:?}");
        assert_eq!(seq.len(), 6);
        assert_eq!(seq.blocks(), orig_blocks.as_slice());
        assert_eq!(pool.refcount(orig_blocks[1]), 2);
        assert_eq!(lazy_attn.to_bits()?, want_attn, "lazy attention corrupted on {dev:?}");
        drop(lazy_attn);

        // 2. Cloned `pool.k_pool(0)` held across `tx.commit()`.
        let held_k = pool.k_pool(0)?.clone();
        {
            let mut tx = pool.begin_append(&mut seq, 3)?;
            for l in 0..layers {
                tx.write_layer(l, &k_add, &v_add)?;
            }
            match tx.commit() {
                Err(Error::InvalidArgument(m)) => assert_eq!(m, EXPECTED),
                other => panic!("expected cloned-pool InvalidArgument on {dev:?}, got {other:?}"),
            }
        }
        assert_eq!(pool.num_free(), orig_free);
        assert_eq!(seq.len(), 6);
        assert_eq!(seq.blocks(), orig_blocks.as_slice());
        assert_eq!(pool.refcount(orig_blocks[1]), 2);
        drop(held_k);

        assert_eq!(pool.gather_layer(1, &seq)?.0.to_bits()?, seq_bits);
        assert_eq!(pool.gather_layer(1, &sibling)?.0.to_bits()?, sib_bits);

        // Once external aliases are dropped, in-place CoW + append succeeds normally.
        append_all_layers(&mut pool, &mut seq, &[k_add.clone(), k_add], &[v_add.clone(), v_add])?;
        assert_eq!(seq.len(), 9);
        assert_eq!(pool.gather_layer(1, &sibling)?.0.to_bits()?, sib_bits);
    }
    Ok(())
}

/// Evaluated non-contiguous (transposed, sliced-offset, broadcast) `block_table`, `seq_lens`, and
/// `offsets` views produce 0-ULP GPU == CPU results on valid inputs and enforce host Invariant I1
/// refusals when OOB values sit outside raw `[0..size]` storage.
#[test]
fn paged_attention_non_contiguous_index_views_0ulp_and_oob_refusal() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    let (num_blocks, h, hkv, bs, hd) = (8usize, 4, 2, 4, 8);
    let scale = 0.25f32;

    let mut gpu_cpu_bits = Vec::new();
    for dev in [Device::Gpu, Device::Cpu] {
        let mut pool = PagedKvPool::new(1, num_blocks, hkv, bs, hd, Dtype::F32, dev)?;
        let k_a = Array::from_slice(&det_vec(501, hkv * 6 * hd, 0.5), &[1, hkv, 6, hd], dev)?;
        let v_a = Array::from_slice(&det_vec(502, hkv * 6 * hd, 0.5), &[1, hkv, 6, hd], dev)?;
        let k_b = Array::from_slice(&det_vec(503, hkv * 6 * hd, 0.5), &[1, hkv, 6, hd], dev)?;
        let v_b = Array::from_slice(&det_vec(504, hkv * 6 * hd, 0.5), &[1, hkv, 6, hd], dev)?;
        let mut seq_a = pool.new_seq();
        let mut seq_b = pool.new_seq();
        append_all_layers(&mut pool, &mut seq_a, &[k_a], &[v_a])?;
        append_all_layers(&mut pool, &mut seq_b, &[k_b], &[v_b])?;
        let (ba, bb) = (seq_a.blocks(), seq_b.blocks());

        // Valid strided views whose raw `[0..size]` prefixes hold OOB sentinel `99`:
        // - `bt_view`: sliced + transposed `[2, 2]` (`!is_row_major()`, `offset == 2`)
        // - `sl_view`: sliced + broadcast `[2]` (`!is_row_major()`, stride `0`, `offset == 1`)
        // - `off_view`: non-zero-offset slice `[2]` (`offset == 1`)
        let bt_view = Array::from_indices(&[99, 99, ba[0], bb[0], ba[1], bb[1]], &[3, 2], dev)?
            .try_slice(0, 1, 3)?
            .try_transpose(&[1, 0])?;
        let sl_view = Array::from_indices(&[99u32, 6u32], &[2], dev)?
            .try_slice(0, 1, 2)?
            .try_broadcast_to(&[2])?;
        let off_view = Array::from_indices(&[99u32, 5u32, 3u32], &[3], dev)?.try_slice(0, 1, 3)?;
        rustymetal::eval(&[&bt_view, &sl_view, &off_view])?;
        assert!(!bt_view.is_row_major() && !sl_view.is_row_major() && off_view.offset() == 1);

        let q = Array::from_slice(&det_vec(505, 2 * h * hd, 0.5), &[2, h, 1, hd], dev)?;
        let got = Array::try_kv_attention_paged(
            &q,
            pool.k_pool(0)?,
            pool.v_pool(0)?,
            &bt_view,
            &sl_view,
            &off_view,
            scale,
            bs,
        )?
        .to_bits()?;
        let want = pool
            .try_attention_layer_batch(0, &[&seq_a, &seq_b], &q, scale, &[5, 3], AttnImpl::Exact)?
            .to_bits()?;
        assert_eq!(got, want, "strided index views != contiguous batch on {dev:?}");
        gpu_cpu_bits.push(got);

        // OOB block ID hidden past `st[0..4]` in a sliced + transposed `block_table`.
        let bt_oob = Array::from_indices(&[0, 0, ba[0], bb[0], ba[1], 99], &[3, 2], dev)?
            .try_slice(0, 1, 3)?
            .try_transpose(&[1, 0])?;
        bt_oob.eval()?;
        match Array::try_kv_attention_paged(&q, pool.k_pool(0)?, pool.v_pool(0)?, &bt_oob, &sl_view, &off_view, scale, bs) {
            Err(Error::InvalidArgument(m)) => {
                assert_eq!(m, "PagedAttention: block_table[1][1] = 99 out of bounds (num_blocks=8)");
            }
            other => panic!("expected strided block_table OOB InvalidArgument on {dev:?}, got {other:?}"),
        }

        // OOB `seq_lens` hidden past `st[0..2]` in a sliced + broadcast `seq_lens` view.
        let sl_oob = Array::from_indices(&[4u32, 4u32, 99u32], &[3], dev)?
            .try_slice(0, 2, 3)?
            .try_broadcast_to(&[2])?;
        sl_oob.eval()?;
        match Array::try_kv_attention_paged(&q, pool.k_pool(0)?, pool.v_pool(0)?, &bt_view, &sl_oob, &off_view, scale, bs) {
            Err(Error::InvalidArgument(m)) => {
                assert_eq!(m, "paged_kv: seq.len 99 exceeds blocks*block_size 8");
            }
            other => panic!("expected strided seq_lens OOB InvalidArgument on {dev:?}, got {other:?}"),
        }

        // OOB `offsets` hidden past `st[0..2]` in a sliced + broadcast `offsets` view.
        let off_oob = Array::from_indices(&[0u32, 0u32, 50u32], &[3], dev)?
            .try_slice(0, 2, 3)?
            .try_broadcast_to(&[2])?;
        off_oob.eval()?;
        match Array::try_kv_attention_paged(&q, pool.k_pool(0)?, pool.v_pool(0)?, &bt_view, &sl_view, &off_oob, scale, bs) {
            Err(Error::InvalidArgument(m)) => {
                assert_eq!(m, "paged_kv: offset 50 + tq 1 exceeds seq.len 6");
            }
            other => panic!("expected strided offsets OOB InvalidArgument on {dev:?}, got {other:?}"),
        }
    }
    assert_eq!(gpu_cpu_bits[0], gpu_cpu_bits[1], "strided index views GPU != CPU");
    Ok(())
}
