#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use crate::array::UnpooledArrayStorage;
use crate::gguf::{ArrayValue, GgmlType, Gguf, Value};
use crate::offload::OffloadWeightFormat;
use crate::ple::PleTable;
use crate::ple_ring::MetalUmaTableChannel;
use crate::tmp_path::TmpPath;
use crate::{Array, BinaryOp, Device, Dtype};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

fn make_ds_plan(ngram_size: usize, n_layers: usize) -> (DeepSeekEngramPlan, BTreeMap<u16, usize>) {
    let heads = ngram_size - 1;
    let head_vocab_sizes = reference::ngram::consecutive_primes_after(11, heads).unwrap();
    let (head_offsets, total_rows) = reference::ngram::checked_prefix_offsets(&head_vocab_sizes, 0).unwrap();
    let layers = (0..n_layers)
        .map(|li| DeepSeekEngramLayerPlan {
            layer_id: li + 1,
            table_id: 0,
            multipliers: (0..ngram_size).map(|i| ((i + li) as u64) * 6 + 11).collect(),
            head_offsets: head_offsets.clone(),
            head_vocab_sizes: head_vocab_sizes.clone(),
        })
        .collect();
    let plan = DeepSeekEngramPlan {
        ngram_size,
        heads_per_ngram: 1,
        compressed_vocab_size: 32,
        token_map: (0..32i32).collect(),
        pad_token_id: 0,
        compressed_pad: 0,
        layers,
        zero_gate_engram_mask: false,
    };
    (plan, BTreeMap::from([(0u16, total_rows as usize)]))
}

#[test]
fn public_resolver_rejects_long_history_and_multilayer_without_mutating_cursor() {
    // 1. Multi-layer DeepSeek41Engram rejected in PleAddressResolver::new_validated.
    let (plan_2l, limits_2l) = make_ds_plan(3, 2);
    assert!(matches!(
        PleAddressResolver::new_validated(AddressingScheme::DeepSeek41Engram(plan_2l), &limits_2l),
        Err(AddressingError::InvalidConfig(_))
    ));

    // 2. ngram_size == 9 works via resolve_cursor and matches unsplit history.
    let (plan9, limits9) = make_ds_plan(9, 1);
    let r9 = PleAddressResolver::new_validated(AddressingScheme::DeepSeek41Engram(plan9), &limits9).unwrap();
    let seq9: Vec<u32> = (1..=9).collect();
    let full9 = r9.resolve_with_prev(&[], &seq9, 1).unwrap();
    let mut c9 = EngramContextCursor::new();
    let p9a = r9.resolve_cursor(&mut c9, &seq9[..8], 1).unwrap();
    let p9b = r9.resolve_cursor(&mut c9, &seq9[8..], 1).unwrap();
    assert_eq!([p9a, p9b].concat(), full9);

    // 3. ngram_size == 10 fails closed in resolve_cursor BEFORE advancing cursor!
    let (plan10, limits10) = make_ds_plan(10, 1);
    let r10 = PleAddressResolver::new_validated(AddressingScheme::DeepSeek41Engram(plan10.clone()), &limits10).unwrap();
    let mut c10 = EngramContextCursor::new();
    c10.advance(&[1, 2, 3]);
    let snapshot = c10;
    assert!(matches!(
        r10.resolve_cursor(&mut c10, &[4, 5], 1),
        Err(AddressingError::InvalidConfig(_))
    ));
    assert_eq!(c10, snapshot, "failed resolve_cursor must leave cursor unchanged");

    // Explicit prev slice in resolve_with_prev matches full-history NgramIndexPlan (row 200, never 181).
    let seq10: Vec<u32> = (1..=10).collect();
    let full10 = r10.resolve_with_prev(&[], &seq10, 1).unwrap();
    let split10_tail = r10.resolve_with_prev(&seq10[..9], &seq10[9..], 1).unwrap();
    assert_eq!(full10.last(), split10_tail.last());
    assert_eq!(split10_tail.last(), Some(&(0u16, Some(200))));
}

#[test]
fn ngram_plan_validates_short_history_lanes_and_commit_presence_atomically() {
    // 1. Short ngram (size 3 <= 9) rejects mismatched Some(long_histories) without panicking.
    let (plan3, limits3) = make_ds_plan(3, 1);
    let idx3 = NgramIndexPlan::DeepSeek41(plan3);
    let mut cursors = [EngramContextCursor::new(), EngramContextCursor::new()];
    cursors[0].advance(&[1, 2]);
    cursors[1].advance(&[3, 4]);
    let snap = cursors;
    let batch = [
        BatchTokenPos { lane: 0, pos: 0, token: 5, kind: TokenStepKind::Normal },
        BatchTokenPos { lane: 1, pos: 0, token: 6, kind: TokenStepKind::Normal },
    ];
    let empty_lh: &[Vec<u32>] = &[];
    let one_lh = [vec![1u32]];
    let three_lh = [vec![1u32], vec![2u32], vec![3u32]];
    assert!(matches!(
        idx3.plan_step(&cursors, Some(empty_lh), &batch, 1, &limits3),
        Err(AddressingError::InvalidConfig(_))
    ));
    assert!(matches!(
        idx3.plan_step(&cursors, Some(&one_lh), &batch, 1, &limits3),
        Err(AddressingError::InvalidConfig(_))
    ));
    assert!(matches!(
        idx3.plan_step(&cursors, Some(&three_lh), &batch, 1, &limits3),
        Err(AddressingError::InvalidConfig(_))
    ));
    assert_eq!(cursors, snap);

    // 2. ngram_size == 10 staged step refuses commit_step with None (and mismatched lane count)
    // without mutating cursors or long_histories!
    let (plan10, limits10) = make_ds_plan(10, 1);
    let idx10 = NgramIndexPlan::DeepSeek41(plan10);
    let mut c10 = [EngramContextCursor::new()];
    c10[0].advance(&[1, 2, 3]);
    let c10_snap = c10;
    let mut lh10 = [vec![1u32, 2, 3]];
    let b10 = [BatchTokenPos { lane: 0, pos: 0, token: 4, kind: TokenStepKind::Normal }];
    let staged = idx10.plan_step(&c10, Some(&lh10), &b10, 1, &limits10).unwrap();

    assert!(matches!(
        NgramIndexPlan::commit_step(&mut c10, None, &staged),
        Err(AddressingError::InvalidConfig(_))
    ));
    assert_eq!(c10, c10_snap, "commit_step(None) on staged long_histories must not mutate cursors");

    let mut bad_lh = [vec![9u32], vec![10u32]];
    assert!(matches!(
        NgramIndexPlan::commit_step(&mut c10, Some(&mut bad_lh), &staged),
        Err(AddressingError::InvalidConfig(_))
    ));
    assert_eq!(c10, c10_snap);
    assert_eq!(bad_lh, [vec![9u32], vec![10u32]]);

    // Matching commit succeeds atomically.
    NgramIndexPlan::commit_step(&mut c10, Some(&mut lh10), &staged).unwrap();
    assert_eq!(c10[0].prev_tokens(4), &[1, 2, 3, 4]);
    assert_eq!(lh10[0], vec![1, 2, 3, 4]);
}

#[test]
fn gguf_engram_load_rejects_huge_fallback_heads_and_even_explicit_multipliers() {
    let run = |label: &str, heads: u32, extra: Vec<(String, Value)>| -> crate::Result<()> {
        let path = TmpPath::new("ds41-engram-load-fail", &format!("{label}.gguf"));
        let mut meta = vec![
            ("general.architecture".into(), Value::String("deepseek41".into())),
            ("deepseek41.block_count".into(), Value::U32(40)),
            ("deepseek41.context_length".into(), Value::U32(128)),
            ("deepseek41.embedding_length".into(), Value::U32(16)),
            ("deepseek41.feed_forward_length".into(), Value::U32(32)),
            ("deepseek41.vocab_size".into(), Value::U32(4)),
            ("deepseek41.attention.head_count".into(), Value::U32(2)),
            ("deepseek41.attention.head_count_kv".into(), Value::U32(1)),
            ("deepseek41.attention.key_length".into(), Value::U32(8)),
            ("deepseek41.attention.value_length".into(), Value::U32(8)),
            ("deepseek41.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
            ("deepseek41.rope.dimension_count".into(), Value::U32(2)),
            ("deepseek41.expert_count".into(), Value::U32(2)),
            ("deepseek41.expert_used_count".into(), Value::U32(1)),
            ("deepseek41.expert_feed_forward_length".into(), Value::U32(8)),
            ("deepseek41.expert_gating_func".into(), Value::U32(4)),
            ("deepseek41.hyper_connection.count".into(), Value::U32(2)),
            ("deepseek41.attention.compress_ratios".into(), Value::Array(ArrayValue::U32(vec![0; 40]))),
            ("deepseek41.ple.layers".into(), Value::Array(ArrayValue::U32(vec![1]))),
            ("deepseek41.ple.ngram_size".into(), Value::U32(3)),
            ("deepseek41.ple.heads_per_ngram".into(), Value::U32(heads)),
            ("deepseek41.embedding_length_per_layer_input".into(), Value::U32(1)),
            ("deepseek41.engram.token_map".into(), Value::Array(ArrayValue::I32(vec![0, 1, -1, 2]))),
            ("deepseek41.engram.pad_token_id".into(), Value::U32(0)),
        ];
        meta.extend(extra);
        let file = std::fs::File::create(&path).map_err(|e| crate::Error::Io(e.to_string()))?;
        let specs = vec![crate::gguf_write::TensorSpec {
            name: "per_layer_token_embd.weight".into(),
            ty: GgmlType::F32,
            dims: vec![1, 32],
        }];
        let mut w = crate::gguf_write::GgufWriter::new(file, &meta, specs)?;
        w.write_tensor(&[0_u8; 32 * 4])?;
        w.finish()?;
        let g = Gguf::open(&path, Device::Cpu)?;
        let _ = crate::gguf::load_engram_for_test(&g, 4, 40)?;
        Ok(())
    };

    // Huge head count in absent-metadata fallback must return Err without huge allocation / panic.
    assert!(run("huge-heads", u32::MAX / 4, vec![]).is_err());

    // Even explicit multiplier must fail at load time (not deferred to forward()).
    let err = run(
        "even-mult",
        1,
        vec![
            ("deepseek41.ple.layer_multipliers".into(), Value::Array(ArrayValue::U64(vec![12, 13, 17]))),
            ("deepseek41.ple.head_offsets".into(), Value::Array(ArrayValue::U64(vec![0, 7]))),
            ("deepseek41.ple.head_vocab_sizes".into(), Value::Array(ArrayValue::U64(vec![7, 11]))),
        ],
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("must be odd"), "expected odd multiplier error at load, got: {err}");
}

#[test]
fn cache_commit_defers_past_uma_publication_fault_and_overlay_epoch_bump() {
    let path = TmpPath::new("cache-commit-boundary", "table.bin");
    let rows = 8usize;
    let cols = 4usize;
    let mut raw = Vec::with_capacity(rows * cols * 4);
    for r in 0..rows {
        for c in 0..cols {
            raw.extend_from_slice(&(((r + 1) * 10 + c + 1) as f32).to_le_bytes());
        }
    }
    std::fs::write(&path, &raw).unwrap();
    let desc = PleTensorDescriptor {
        table_id: 0,
        tensor_name: "per_layer_token_embd.weight".into(),
        shard_path: path.to_path_buf(),
        data_offset: 0,
        rows,
        cols,
        row_bytes: cols * 4,
        format: OffloadWeightFormat::Dense(Dtype::F32),
        scale: None,
        has_scale_tensor: false,
    };
    let budget = ShardedRowCache::min_active_budget_bytes();

    // Subcase A: UMA publication fault leaves cache completely unchanged (no hit/miss/policy/admission).
    {
        let table = PleTable::from_streamed_descriptor(desc.clone(), budget, Dtype::F32, u64::MAX).unwrap();
        // Warm row 0 via owned finish.
        let t0 = table.submit_step_rows(0, &[Some(0)], 1, 1, cols, Dtype::F32).unwrap().unwrap();
        let _ = t0.finish(Device::Cpu).unwrap();
        assert_eq!(table.streamed_cache_contains(0, 0), Some(true));
        assert_eq!(table.streamed_cache_contains(0, 1), Some(false));
        let snap_before = table.streamed_cache_policy_snapshot_for_test().unwrap();

        let ring = Mutex::new(MetalUmaTableChannel::<UnpooledArrayStorage>::new(4096));
        let t1 = table.submit_step_rows(0, &[Some(0), Some(1)], 1, 2, cols, Dtype::F32).unwrap().unwrap();
        let err = t1
            .finish_with_metal_consumer_alloc_for_test(
                Device::Gpu,
                &ring,
                |rows_arr| {
                    let one = Array::scalar(1.0_f32, rows_arr.device())?;
                    let out = rows_arr.try_binary(&one, BinaryOp::Add)?;
                    Ok((vec![out.clone()], out))
                },
                |_| Err("injected UMA alloc failure".into()),
            )
            .err()
            .expect("UMA alloc fault must fail");
        assert!(err.to_string().contains("injected UMA alloc failure"));
        assert_eq!(table.streamed_cache_contains(0, 0), Some(true), "warm row must remain resident on fault");
        assert_eq!(table.streamed_cache_contains(0, 1), Some(false), "cold row must not admit on publication fault");
        let snap_after = table.streamed_cache_policy_snapshot_for_test().unwrap();
        assert_eq!(snap_after.hits, snap_before.hits, "cache_hits must not change on publication fault");
        assert_eq!(snap_after.misses, snap_before.misses, "cache_misses must not change on publication fault");
        assert_eq!(
            snap_after, snap_before,
            "recency, tier, bytes_used, and frequency-sketch policy state must remain unchanged on publication fault"
        );

        // Sanity: a succeeding step commits hit + miss + admission and mutates the policy snapshot.
        let t_ok = table.submit_step_rows(0, &[Some(0), Some(1)], 1, 2, cols, Dtype::F32).unwrap().unwrap();
        let _ = t_ok.finish(Device::Cpu).unwrap();
        let snap_committed = table.streamed_cache_policy_snapshot_for_test().unwrap();
        assert_eq!(snap_committed.hits, snap_before.hits + 1);
        assert_eq!(snap_committed.misses, snap_before.misses + 1);
        assert_eq!(table.streamed_cache_contains(0, 1), Some(true));
        assert_ne!(snap_committed, snap_before);
    }

    // Subcase B: Overlay apply+restore during in-flight step leaves hits, misses, policy, and cold row unchanged!
    {
        let mut store = StreamedPleStore::open(BTreeMap::from([(0u16, desc)]), budget, Dtype::F32, u64::MAX).unwrap();
        store.submit_step(&[(0, Some(0))], 1, 1, cols, Dtype::F32).unwrap();
        let _ = store.finish_step(Device::Cpu).unwrap();
        assert!(store.cache_contains(&RowKey { table_id: 0, row_idx: 0 }));
        assert!(!store.cache_contains(&RowKey { table_id: 0, row_idx: 2 }));

        // Submit step with warm row 0 + cold row 2, then bump overlay_version via apply+restore on row 3.
        store.submit_step(&[(0, Some(0)), (0, Some(2))], 1, 2, cols, Dtype::F32).unwrap();
        let undo = store.apply_overlay(0, &[3], 0.5_f32).unwrap();
        store.restore_overlay(&undo);
        let hits_before = store.cache_hits();
        let misses_before = store.cache_misses();
        let used_before = store.cache_bytes_used();
        let snap_before = store.cache_policy_snapshot_for_test();

        let vals = store.finish_step(Device::Cpu).unwrap().to_vec().unwrap();
        assert_eq!(vals[0], 11.0);
        assert_eq!(vals[cols], 31.0);
        assert_eq!(store.cache_hits(), hits_before, "hits must not mutate after overlay epoch bump");
        assert_eq!(store.cache_misses(), misses_before, "misses must not mutate after overlay epoch bump");
        assert_eq!(store.cache_bytes_used(), used_before, "cache bytes must not change after epoch bump");
        assert_eq!(
            store.cache_policy_snapshot_for_test(),
            snap_before,
            "policy state must not mutate after overlay epoch bump"
        );
        assert!(
            !store.cache_contains(&RowKey { table_id: 0, row_idx: 2 }),
            "cold row must not admit after overlay epoch bump"
        );
    }
}

#[test]
fn inactive_batch_pad_zeroes_dirty_reused_slots_in_active_dtype() {
    use kernels::metal::sys::scatter::{AlignedDiskRead, ScatterBackendKind, ScatterReadBackend};

    struct CountingMemBackend {
        shard: Vec<u8>,
        reads_issued: Arc<AtomicUsize>,
    }
    impl ScatterReadBackend for CountingMemBackend {
        fn kind(&self) -> ScatterBackendKind { ScatterBackendKind::DarwinBufferedPool }
        fn shard_count(&self) -> usize { 1 }
        fn shard_len(&self, idx: usize) -> Option<u64> { (idx == 0).then_some(self.shard.len() as u64) }
        fn read_scatter(
            &self,
            reads: &[AlignedDiskRead],
            on_slot: &mut dyn FnMut(usize, &[u8]) -> std::io::Result<()>,
        ) -> std::io::Result<()> {
            self.reads_issued.fetch_add(reads.len(), Ordering::Relaxed);
            for (i, r) in reads.iter().enumerate() {
                let off = r.aligned_offset as usize;
                let valid = (self.shard.len() - off).min(r.aligned_len as usize);
                on_slot(i, &self.shard[off..off + valid])?;
            }
            Ok(())
        }
    }

    let cols = 4usize;
    let rows = 4usize;
    let row_vals: [[f32; 4]; 4] = [
        [-0.0_f32, -3.5, 7.25, -0.0],
        [-0.0_f32, -2.25, -0.0_f32, 4.5],
        [9.25_f32, -0.5, 2.75, -6.125],
        [-1.0_f32, 0.25, -4.0, 8.5],
    ];
    let mut shard = vec![0_u8; 4096];
    for (r, rv) in row_vals.iter().enumerate() {
        for (c, &v) in rv.iter().enumerate() {
            let off = (r * cols + c) * 4;
            shard[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let reads_issued = Arc::new(AtomicUsize::new(0));
        let backend = CountingMemBackend { shard: shard.clone(), reads_issued: Arc::clone(&reads_issued) };
        let desc = PleTensorDescriptor {
            table_id: 0,
            tensor_name: "dirty".into(),
            shard_path: std::path::PathBuf::from("dirty.bin"),
            data_offset: 0,
            rows,
            cols,
            row_bytes: cols * 4,
            format: OffloadWeightFormat::Dense(Dtype::F32),
            scale: None,
            has_scale_tensor: false,
        };
        let store = StreamedPleStore::open_with_backend(BTreeMap::from([(0u16, desc)]), 0, dt, Box::new(backend)).unwrap();
        let table = PleTable::from_streamed_store_for_test(store, rows, cols);
        let ring = Mutex::new(MetalUmaTableChannel::<UnpooledArrayStorage>::new(4096));
        let mul_one = |rows_arr: &Array| -> crate::Result<(Vec<Array>, Array)> {
            let one = Array::scalar(1.0_f32, rows_arr.device())?.try_astype(dt)?;
            let out = rows_arr.try_binary(&one, BinaryOp::Mul)?;
            Ok((vec![out.clone()], out))
        };

        // Publish 1 (slot 0): dirty lane 1 with both -0.0 and nonzero words, then retire.
        let t0 = table.submit_step_rows(0, &[Some(0), Some(1)], 2, 1, cols, dt).unwrap().unwrap();
        let out0 = t0.finish_with_metal_consumer(Device::Gpu, &ring, mul_one).unwrap();
        assert_eq!(out0.ring_binding.unwrap().slot, 0);
        let id0 = out0.rows_storage_id.unwrap();
        let dirty_bits = out0.output.to_bits().unwrap();
        let neg_zero_bits = match dt {
            Dtype::F32 => 0x8000_0000_u32,
            Dtype::F16 | Dtype::BF16 => 0x8000_u32,
            Dtype::U32 => unreachable!(),
        };
        assert_eq!(dirty_bits[cols], neg_zero_bits, "dirty lane 1 must contain -0.0 before reuse for {dt:?}");
        assert_eq!(dirty_bits[cols + 2], neg_zero_bits, "dirty lane 1 must contain -0.0 before reuse for {dt:?}");
        assert_ne!(dirty_bits[cols + 1], 0, "dirty lane 1 must contain nonzero word before reuse for {dt:?}");
        assert_ne!(dirty_bits[cols + 3], 0, "dirty lane 1 must contain nonzero word before reuse for {dt:?}");
        drop(out0);

        // Publish 2 (slot 1): dirty with nonzero values, then retire.
        let t1 = table.submit_step_rows(0, &[Some(2), Some(3)], 2, 1, cols, dt).unwrap().unwrap();
        let out1 = t1.finish_with_metal_consumer(Device::Gpu, &ring, mul_one).unwrap();
        assert_eq!(out1.ring_binding.unwrap().slot, 1);
        drop(out1);

        // Publish 3: MUST reuse dirty slot 0 with live row 2 + skipped None (`InactiveBatchPad`).
        let t2 = table.submit_step_rows(0, &[Some(2), None], 2, 1, cols, dt).unwrap().unwrap();
        let out2 = t2.finish_with_metal_consumer(Device::Gpu, &ring, mul_one).unwrap();
        assert_eq!(out2.ring_binding.unwrap().slot, 0, "3rd publish must reuse slot 0 for {dt:?}");
        assert_eq!(out2.rows_storage_id, Some(id0), "must reuse original dirty Unpooled storage");
        let uma_bits = out2.output.to_bits().unwrap();
        drop(out2);

        // Exact bit parity against owned fallback path for both live and skipped (+0.0) words!
        let owned_bits = table
            .submit_step_rows(0, &[Some(2), None], 2, 1, cols, dt)
            .unwrap()
            .unwrap()
            .finish(Device::Gpu)
            .unwrap()
            .to_bits()
            .unwrap();
        assert_eq!(uma_bits, owned_bits, "dirty reused UMA slot must match owned output for {dt:?}");
        assert!(uma_bits[cols..].iter().all(|&b| b == 0), "skipped lane must be literal +0.0 for {dt:?}");

        // Pure skipped step `[None, None]` must issue ZERO physical reads!
        let before_skip_reads = reads_issued.load(Ordering::Relaxed);
        let t3 = table.submit_step_rows(0, &[None, None], 2, 1, cols, dt).unwrap().unwrap();
        let out3 = t3.finish_with_metal_consumer(Device::Gpu, &ring, mul_one).unwrap();
        let skip_bits = out3.output.to_bits().unwrap();
        assert!(skip_bits.iter().all(|&b| b == 0));
        assert_eq!(
            reads_issued.load(Ordering::Relaxed),
            before_skip_reads,
            "skipped rows must issue 0 physical reads for {dt:?}"
        );
    }
}
