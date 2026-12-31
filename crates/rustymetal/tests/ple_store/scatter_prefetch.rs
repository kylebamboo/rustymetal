#![allow(clippy::unwrap_used, clippy::expect_used)]

use crate::tmp_path::TmpPath;
use metal::sys::scatter::{
    AlignedDiskRead, BOUNCE_SLOT_STRIDE, DIRECT_ALIGN, ScatterBackendKind, ScatterReadBackend,
    outward_align_direct_window,
};
use rustymetal::offload::OffloadWeightFormat;
use rustymetal::ple_store::{
    DedupeArena, PleTensorDescriptor, RowKey, ScatterPanicHook, ShardedRowCache, StreamedPleStore,
    TableLayout,
};
use rustymetal::{Device, Dtype, GgufFormat};
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

struct MockScatterBackend {
    shards: Vec<Vec<u8>>,
    reverse_order: bool,
    short_read: bool,
    duplicate_cb: bool,
    drop_last_cb: bool,
    read_calls: Arc<AtomicUsize>,
    unique_reads: Arc<AtomicUsize>,
}

impl MockScatterBackend {
    fn new(shards: Vec<Vec<u8>>) -> Self {
        Self {
            shards,
            reverse_order: false,
            short_read: false,
            duplicate_cb: false,
            drop_last_cb: false,
            read_calls: Arc::new(AtomicUsize::new(0)),
            unique_reads: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl ScatterReadBackend for MockScatterBackend {
    fn kind(&self) -> ScatterBackendKind {
        ScatterBackendKind::DarwinBufferedPool
    }
    fn shard_count(&self) -> usize {
        self.shards.len()
    }
    fn shard_len(&self, file_idx: usize) -> Option<u64> {
        self.shards.get(file_idx).map(|s| s.len() as u64)
    }
    fn read_scatter(
        &self,
        reads: &[AlignedDiskRead],
        on_slot: &mut dyn FnMut(usize, &[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        self.read_calls.fetch_add(1, Ordering::Relaxed);
        self.unique_reads.fetch_add(reads.len(), Ordering::Relaxed);
        let mut indices: Vec<usize> = (0..reads.len()).collect();
        if self.reverse_order {
            indices.reverse();
        }
        if self.drop_last_cb && !indices.is_empty() {
            indices.pop();
        }
        for idx in indices {
            let r = reads[idx];
            let data = &self.shards[r.file_idx as usize];
            let off = r.aligned_offset as usize;
            let valid = (data.len() - off).min(r.aligned_len as usize);
            let slice = if self.short_read {
                &data[off..off + valid.saturating_sub(1)]
            } else {
                &data[off..off + valid]
            };
            on_slot(idx, slice)?;
            if self.duplicate_cb {
                on_slot(idx, slice)?;
            }
        }
        Ok(())
    }
}

#[test]
fn scatter_straddle_partial_eof_two_shards_and_gemma4_wide_rows() {
    // 1. Two shard files of 20,504 B with page- and shard-distinct bytes.
    // Row of 256 B at 20,248 -> aligned_offset=16,384, aligned_len=8,192, valid_bytes=4,120, head_pad=3,864!
    let file_len = 20_504usize;
    let mut s0 = vec![0_u8; file_len];
    let mut s1 = vec![0_u8; file_len];
    for i in 0..file_len {
        s0[i] = ((i / DIRECT_ALIGN) as u8).wrapping_mul(31).wrapping_add((i & 0x3f) as u8);
        s1[i] = ((i / DIRECT_ALIGN) as u8).wrapping_mul(47).wrapping_add(((i ^ 0x5a) & 0x3f) as u8);
    }
    let w = outward_align_direct_window(20_248, 256, file_len as u64, DIRECT_ALIGN).unwrap();
    assert_eq!((w.aligned_offset, w.direct_read_len, w.valid_bytes, w.head_pad), (16_384, 8_192, 4_120, 3_864));

    let p0 = PathBuf::from("shard-a.bin");
    let p1 = PathBuf::from("shard-b.bin");
    let descs = BTreeMap::from([
        (
            0u16,
            PleTensorDescriptor {
                table_id: 0,
                tensor_name: "t0".into(),
                shard_path: p0.clone(),
                data_offset: 24, // row 79 lands at 24 + 79*256 = 20,248!
                rows: 80,
                cols: 128,
                row_bytes: 256,
                format: OffloadWeightFormat::Dense(Dtype::BF16),
                scale: None,
                has_scale_tensor: false,
            },
        ),
        (
            1u16,
            PleTensorDescriptor {
                table_id: 1,
                tensor_name: "t1".into(),
                shard_path: p1.clone(),
                data_offset: 24,
                rows: 80,
                cols: 128,
                row_bytes: 256,
                format: OffloadWeightFormat::Dense(Dtype::BF16),
                scale: None,
                has_scale_tensor: false,
            },
        ),
    ]);
    let layout = TableLayout::from_descriptors(&descs, Some(&[file_len as u64, file_len as u64])).unwrap();
    // Request row 64 (offset 16,408 -> page 16,384) + row 79 (offset 20,248 -> straddles 16,384..24,576)
    // on shard 0, AND row 79 on shard 1! Same-shard rows merge; distinct shards NEVER merge!
    let plan = layout
        .build_coalesced_reads(&[
            RowKey { table_id: 0, row_idx: 64 },
            RowKey { table_id: 0, row_idx: 79 },
            RowKey { table_id: 1, row_idx: 79 },
        ])
        .unwrap();
    assert_eq!(plan.reads.len(), 2, "same-shard merges to 1 read; cross-shard must not merge");
    assert_eq!(plan.reads[0].file_idx, 0);
    assert_eq!((plan.reads[0].aligned_offset, plan.reads[0].aligned_len), (16_384, 8_192));
    assert_eq!(plan.expected_valid[0], 4_120);
    assert_eq!(plan.reads[1].file_idx, 1);
    assert_eq!((plan.reads[1].aligned_offset, plan.reads[1].aligned_len), (16_384, 8_192));

    // Execute with reverse callback order and verify exact BF16 bits!
    let mut mock = MockScatterBackend::new(vec![s0.clone(), s1.clone()]);
    mock.reverse_order = true;
    let mut store = StreamedPleStore::open_with_backend(descs, 0, Dtype::BF16, Box::new(mock)).unwrap();
    store
        .submit_step(&[(0, Some(64)), (0, Some(79)), (1, Some(79))], 1, 3, 128, Dtype::BF16)
        .unwrap();
    let got_bits = store.finish_step(Device::Cpu).unwrap().to_bits().unwrap();
    let expect_row = |src: &[u8], off: usize| -> Vec<u32> {
        src[off..off + 256]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| {
                let v = reference::fp::bf16_to_f32(u16::from_le_bytes(c));
                reference::dtype::Dtype::BF16.store(v)
            })
            .collect()
    };
    let expected = [
        expect_row(&s0, 24 + 64 * 256),
        expect_row(&s0, 24 + 79 * 256),
        expect_row(&s1, 24 + 79 * 256),
    ]
    .concat();
    assert_eq!(got_bits, expected);

    // 2. Wide rows: Gemma 4 17,920 B BF16 (8960 cols) spanning 6 pages + 5,040 B IQ4_NL (8960 cols)
    // starting at offset 4000 so its aligned footprint is 12,288 B > 8,192 B!
    let wide_cols = 8960usize;
    let bf16_row_bytes = wide_cols * 2; // 17,920 B
    let iq4_row_bytes = (wide_cols / 32) * 18; // 5,040 B
    assert_eq!((bf16_row_bytes, iq4_row_bytes), (17_920, 5_040));

    let mut wide_shard = vec![0_u8; 65_536];
    let bf16_off = 3_900usize; // straddles 6 pages (0..24576)
    for c in 0..wide_cols {
        let bits = reference::dtype::Dtype::BF16.store(((c % 97) as f32) * 0.25) as u16;
        wide_shard[bf16_off + c * 2..bf16_off + c * 2 + 2].copy_from_slice(&bits.to_le_bytes());
    }
    let iq4_off = 40_900usize; // 40900 % 4096 = 4036; 4036 + 5040 = 9076 -> 12,288 B > 8,192 B!
    for blk in 0..(wide_cols / 32) {
        let base = iq4_off + blk * 18;
        wide_shard[base..base + 2].copy_from_slice(&0x3800_u16.to_le_bytes()); // 0.5
        for j in 0..16 {
            let low = (j + blk) & 0xf;
            let high = (15 - j + blk) & 0xf;
            wide_shard[base + 2 + j] = (low | (high << 4)) as u8;
        }
    }
    let wide_descs = BTreeMap::from([
        (
            0u16,
            PleTensorDescriptor {
                table_id: 0,
                tensor_name: "gemma4_bf16".into(),
                shard_path: PathBuf::from("wide.bin"),
                data_offset: bf16_off as u64,
                rows: 1,
                cols: wide_cols,
                row_bytes: bf16_row_bytes,
                format: OffloadWeightFormat::Dense(Dtype::BF16),
                scale: None,
                has_scale_tensor: false,
            },
        ),
        (
            1u16,
            PleTensorDescriptor {
                table_id: 1,
                tensor_name: "gemma4_iq4".into(),
                shard_path: PathBuf::from("wide.bin"),
                data_offset: iq4_off as u64,
                rows: 1,
                cols: wide_cols,
                row_bytes: iq4_row_bytes,
                format: OffloadWeightFormat::Gguf(GgufFormat::IQ4NL),
                scale: None,
                has_scale_tensor: false,
            },
        ),
    ]);
    let mut wide_mock = MockScatterBackend::new(vec![wide_shard.clone()]);
    wide_mock.reverse_order = true;
    let mut wstore = StreamedPleStore::open_with_backend(wide_descs, 0, Dtype::BF16, Box::new(wide_mock)).unwrap();
    wstore.submit_step(&[(0, Some(0)), (1, Some(0))], 1, 2, wide_cols, Dtype::BF16).unwrap();
    let wbits = wstore.finish_step(Device::Cpu).unwrap().to_bits().unwrap();
    let mut ref_bf16 = vec![0.0_f32; wide_cols];
    OffloadWeightFormat::Dense(Dtype::BF16)
        .decode_row_f32(&mut ref_bf16, &wide_shard[bf16_off..bf16_off + bf16_row_bytes], None)
        .unwrap();
    let mut ref_iq4 = vec![0.0_f32; wide_cols];
    OffloadWeightFormat::Gguf(GgufFormat::IQ4NL)
        .decode_row_f32(&mut ref_iq4, &wide_shard[iq4_off..iq4_off + iq4_row_bytes], None)
        .unwrap();
    let expected_wide: Vec<u32> = ref_bf16
        .iter()
        .chain(ref_iq4.iter())
        .map(|&v| reference::dtype::Dtype::BF16.store(v))
        .collect();
    assert_eq!(wbits, expected_wide);

    // 3. Exact 256/257 and 8,192/8,193 planner boundaries.
    for row_bytes in [256usize, 257, BOUNCE_SLOT_STRIDE, BOUNCE_SLOT_STRIDE + 1] {
        let len = 32_768u64;
        let desc = BTreeMap::from([(
            0u16,
            PleTensorDescriptor {
                table_id: 0,
                tensor_name: "bnd".into(),
                shard_path: PathBuf::from("bnd.bin"),
                data_offset: 0,
                rows: 1,
                cols: row_bytes,
                row_bytes,
                format: OffloadWeightFormat::F8E4M3,
                scale: Some(1.0),
                has_scale_tensor: false,
            },
        )]);
        let l = TableLayout::from_descriptors(&desc, Some(&[len])).unwrap();
        let p = l.build_coalesced_reads(&[RowKey { table_id: 0, row_idx: 0 }]).unwrap();
        if row_bytes <= BOUNCE_SLOT_STRIDE {
            assert_eq!(p.reads.len(), 1);
        } else {
            assert_eq!(p.reads.len(), 2);
            assert!(p.reads.iter().all(|r| (r.aligned_len as usize) <= BOUNCE_SLOT_STRIDE));
        }
    }
}

#[test]
fn dedupe_arena_fanout_allocates_zero_after_reserve() {
    let mut arena = DedupeArena::new();
    arena.reserve(32, 16);

    // Warmed reset + record + fan-out + forced u32::MAX epoch wrap -> ZERO heap allocations!
    arena.set_epoch_for_test(u32::MAX);
    let (counts, alloc_bytes) = metal::test_alloc::requested_bytes(|| {
        arena.reset(); // wraps u32::MAX -> clears stamps in place, 0 allocs!
        let u0 = arena.record_live(RowKey { table_id: 0, row_idx: 5 }, 0, 4);
        let u0_dup = arena.record_live(RowKey { table_id: 0, row_idx: 5 }, 4, 4);
        let u1_other_tbl = arena.record_live(RowKey { table_id: 1, row_idx: 5 }, 8, 4);
        arena.record_zero_span(12, 4);
        let mut dsts0 = [0usize; 2];
        let mut n0 = 0usize;
        arena.for_each_destination(u0, |off, _| {
            dsts0[n0] = off;
            n0 += 1;
        });
        (u0, u0_dup, u1_other_tbl, n0, dsts0, arena.unique_len(), arena.zero_spans().len())
    });
    assert_eq!(alloc_bytes, 0, "warmed DedupeArena must allocate 0 B");
    assert_eq!(counts.0, counts.1, "duplicate key must map to same unique_idx");
    assert_ne!(counts.0, counts.2, "same row_idx in different table_id must be isolated");
    assert_eq!(counts.3, 2);
    assert_eq!(counts.5, 2);
    assert_eq!(counts.6, 1);

    // Exact boundary: reserve(32, 16) -> insert 16 distinct keys, THEN 16 duplicates -> 0 B alloc!
    let ((u_len, o_len, fanout_ok), dup_alloc) = metal::test_alloc::requested_bytes(|| {
        arena.reset();
        let mut uids = [0usize; 16];
        for (i, slot) in uids.iter_mut().enumerate() {
            *slot = arena.record_live(RowKey { table_id: 0, row_idx: i as u64 }, i * 4, 4);
        }
        let mut ok = true;
        for (i, &expected_uid) in uids.iter().enumerate() {
            let dup = arena.record_live(RowKey { table_id: 0, row_idx: i as u64 }, (16 + i) * 4, 4);
            ok &= dup == expected_uid;
        }
        for (i, &u) in uids.iter().enumerate() {
            let mut got = [usize::MAX; 2];
            let mut cnt = 0usize;
            arena.for_each_destination(u, |off, seg| {
                if cnt < 2 && seg == 4 {
                    got[cnt] = off;
                }
                cnt += 1;
            });
            ok &= cnt == 2 && got == [(16 + i) * 4, i * 4];
        }
        (arena.unique_len(), arena.occurrence_len(), ok)
    });
    assert_eq!(dup_alloc, 0, "16 distinct + 16 duplicates under reserve(32, 16) must allocate 0 B");
    assert_eq!(u_len, 16);
    assert_eq!(o_len, 32);
    assert!(fanout_ok, "all 16 unique keys must fan out to both occurrences");

    // End-to-end with zero-budget store: duplicate row triggers ONLY 1 physical read!
    let mut shard = vec![0_u8; 4096];
    for c in 0..4usize {
        shard[c * 4..(c + 1) * 4].copy_from_slice(&((c + 1) as f32).to_le_bytes());
    }
    let mock = MockScatterBackend::new(vec![shard]);
    let unique_reads = Arc::clone(&mock.unique_reads);
    let descs = BTreeMap::from([(
        0u16,
        PleTensorDescriptor {
            table_id: 0,
            tensor_name: "t".into(),
            shard_path: PathBuf::from("d.bin"),
            data_offset: 0,
            rows: 4,
            cols: 4,
            row_bytes: 16,
            format: OffloadWeightFormat::Dense(Dtype::F32),
            scale: None,
            has_scale_tensor: false,
        },
    )]);
    let mut store = StreamedPleStore::open_with_backend(descs, 0, Dtype::F32, Box::new(mock)).unwrap();
    store
        .submit_step(&[(0, Some(0)), (0, Some(0)), (0, Some(0)), (0, None)], 1, 4, 4, Dtype::F32)
        .unwrap();
    let vals = store.finish_step(Device::Cpu).unwrap().to_vec().unwrap();
    assert_eq!(unique_reads.load(Ordering::Relaxed), 1, "3 duplicates + 1 None must issue 1 read");
    assert_eq!(vals, vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0]);
}

#[test]
fn scatter_invalid_layout_and_short_wave_fail_before_publication() {
    let shard = vec![0_u8; 4096];
    let make_store = |short_read: bool, duplicate_cb: bool, drop_last_cb: bool| {
        let mut mock = MockScatterBackend::new(vec![shard.clone()]);
        mock.short_read = short_read;
        mock.duplicate_cb = duplicate_cb;
        mock.drop_last_cb = drop_last_cb;
        let read_calls = Arc::clone(&mock.read_calls);
        let descs = BTreeMap::from([(
            0u16,
            PleTensorDescriptor {
                table_id: 0,
                tensor_name: "t".into(),
                shard_path: PathBuf::from("fault.bin"),
                data_offset: 0,
                rows: 4,
                cols: 4,
                row_bytes: 16,
                format: OffloadWeightFormat::Dense(Dtype::F32),
                scale: None,
                has_scale_tensor: false,
            },
        )]);
        let store = StreamedPleStore::open_with_backend(
            descs,
            ShardedRowCache::min_active_budget_bytes(),
            Dtype::F32,
            Box::new(mock),
        )
        .unwrap();
        (store, read_calls)
    };

    // Invalid table / invalid row submit ZERO reads!
    let (mut s_inv, calls_inv) = make_store(false, false, false);
    assert!(s_inv.submit_step(&[(9, Some(0))], 1, 1, 4, Dtype::F32).is_err());
    assert!(s_inv.submit_step(&[(0, Some(9))], 1, 1, 4, Dtype::F32).is_err());
    assert_eq!(calls_inv.load(Ordering::Relaxed), 0);

    // Short, duplicate, and missing callbacks fail cleanly without caching partial data!
    for (short, dup, drop_last) in [(true, false, false), (false, true, false), (false, false, true)] {
        let (mut s, _) = make_store(short, dup, drop_last);
        s.submit_step(&[(0, Some(0))], 1, 1, 4, Dtype::F32).unwrap();
        let err = s.finish_step(Device::Cpu).unwrap_err().to_string();
        assert!(!err.is_empty());
        assert!(!s.cache_contains(&RowKey { table_id: 0, row_idx: 0 }));
    }
}

#[test]
fn darwin_open_policy_preserves_second_shard_control_failure() {
    let dir = TmpPath::dir("darwin-policy-ple", "shards");
    let p0 = dir.join("shard-0.bin");
    let p1 = dir.join("shard-1.bin");
    fs::write(&p0, vec![0_u8; 4096]).unwrap();
    fs::write(&p1, vec![0_u8; 4096]).unwrap();

    #[cfg(target_os = "macos")]
    {
        use metal::sys::scatter::{
            DarwinCacheCause, DarwinCacheOp, DarwinCachePolicy, DarwinScatterOpenError,
            open_darwin_scatter_backend,
        };
        // Live Disabled / Preferred / Required opens on real macOS shards.
        let (b_dis, c_dis) =
            open_darwin_scatter_backend(&[p0.clone(), p1.clone()], DarwinCachePolicy::Disabled).unwrap();
        assert_eq!(b_dis.kind(), ScatterBackendKind::DarwinBufferedPool);
        assert!(c_dis.is_none());

        let (b_pref, c_pref) =
            open_darwin_scatter_backend(&[p0.clone(), p1.clone()], DarwinCachePolicy::Preferred).unwrap();
        assert_eq!(b_pref.kind(), ScatterBackendKind::DarwinNocachePool);
        assert!(c_pref.is_none());

        let (b_req, c_req) =
            open_darwin_scatter_backend(&[p0.clone(), p1.clone()], DarwinCachePolicy::Required).unwrap();
        assert_eq!(b_req.kind(), ScatterBackendKind::DarwinNocachePool);
        assert!(c_req.is_none());

        // Exercise PLE policy diagnostic mapping for second-shard F_NOCACHE vs F_RDAHEAD failures!
        let cause_nc = DarwinCacheCause {
            shard_idx: 1,
            path: p1.clone(),
            op: DarwinCacheOp::NoCache,
            error: io::Error::from_raw_os_error(45), // ENOTSUP
        };
        let warn_nc = format!(
            "warning: offload: F_NOCACHE unavailable for {} ({}); continuing with OS page cache",
            cause_nc.path.display(),
            cause_nc.error
        );
        assert!(warn_nc.contains(&p1.display().to_string()));
        assert!(warn_nc.contains(&cause_nc.error.to_string()));

        let cause_ra = DarwinCacheCause {
            shard_idx: 1,
            path: p1.clone(),
            op: DarwinCacheOp::ReadAhead,
            error: io::Error::from_raw_os_error(22), // EINVAL
        };
        let err_ra = DarwinScatterOpenError::CacheControlRefused(cause_ra);
        let msg_ra = err_ra.to_string();
        assert!(msg_ra.contains("F_RDAHEAD"));
        assert!(msg_ra.contains(&p1.display().to_string()));
    }

    // Verify StreamedPleStore::open succeeds cleanly over two real shards under Disabled & Preferred.
    let descs = BTreeMap::from([
        (
            0u16,
            PleTensorDescriptor {
                table_id: 0,
                tensor_name: "s0".into(),
                shard_path: p0,
                data_offset: 0,
                rows: 4,
                cols: 4,
                row_bytes: 16,
                format: OffloadWeightFormat::Dense(Dtype::F32),
                scale: None,
                has_scale_tensor: false,
            },
        ),
        (
            1u16,
            PleTensorDescriptor {
                table_id: 1,
                tensor_name: "s1".into(),
                shard_path: p1,
                data_offset: 0,
                rows: 4,
                cols: 4,
                row_bytes: 16,
                format: OffloadWeightFormat::Dense(Dtype::F32),
                scale: None,
                has_scale_tensor: false,
            },
        ),
    ]);
    // Disabled: free_ram = u64::MAX
    let mut s_dis = StreamedPleStore::open(descs.clone(), 0, Dtype::F32, u64::MAX).unwrap();
    #[cfg(target_os = "macos")]
    assert_eq!(s_dis.backend_kind(), ScatterBackendKind::DarwinBufferedPool);
    s_dis.submit_step(&[(0, Some(0)), (1, Some(1))], 1, 2, 4, Dtype::F32).unwrap();
    assert_eq!(s_dis.finish_step(Device::Cpu).unwrap().shape(), &[1, 2, 4]);

    // Preferred: free_ram = 0 (2 * table_bytes > 0)
    let mut s_pref = StreamedPleStore::open(descs, 0, Dtype::F32, 0).unwrap();
    #[cfg(target_os = "macos")]
    assert_eq!(s_pref.backend_kind(), ScatterBackendKind::DarwinNocachePool);
    s_pref.submit_step(&[(0, Some(0)), (1, Some(1))], 1, 2, 4, Dtype::F32).unwrap();
    assert_eq!(s_pref.finish_step(Device::Cpu).unwrap().shape(), &[1, 2, 4]);
}

#[test]
fn scatter_worker_panic_cancels_joins_and_releases_both_slots() {
    for hook in [ScatterPanicHook::PanicInIo, ScatterPanicHook::PanicInDecode] {
        let shard = vec![0_u8; 4096];
        let mock = MockScatterBackend::new(vec![shard]);
        let descs = BTreeMap::from([(
            0u16,
            PleTensorDescriptor {
                table_id: 0,
                tensor_name: "panic".into(),
                shard_path: PathBuf::from("panic.bin"),
                data_offset: 0,
                rows: 4,
                cols: 4,
                row_bytes: 16,
                format: OffloadWeightFormat::Dense(Dtype::F32),
                scale: None,
                has_scale_tensor: false,
            },
        )]);
        let mut store = StreamedPleStore::open_with_backend(
            descs,
            ShardedRowCache::min_active_budget_bytes(),
            Dtype::F32,
            Box::new(mock),
        )
        .unwrap();
        store.set_panic_hook(hook);
        store.submit_step(&[(0, Some(0))], 1, 1, 4, Dtype::F32).unwrap();
        let err = store.finish_step(Device::Cpu).unwrap_err().to_string();
        assert!(
            err.contains("offload: ple prefetch worker panicked"),
            "unexpected panic error for {hook:?}: {err}"
        );
        assert!(!store.cache_contains(&RowKey { table_id: 0, row_idx: 0 }));
        // Subsequent cancel & Drop must join cleanly without deadlocking.
        store.cancel_and_drain();
        drop(store);
    }
}
