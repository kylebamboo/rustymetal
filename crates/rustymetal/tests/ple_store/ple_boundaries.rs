//! PLE/Engram shard extents, row addressing, and prefetch/cache isolation.

use crate::tmp_path::TmpPath;
use rustymetal::gguf::{GgmlType, parse_header};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::offload::{OffloadOptions, OffloadWeightFormat};
use rustymetal::ple::PleTable;
use rustymetal::ple_store::{
    AddressingError, AddressingScheme, EngramContextCursor, HashedNgramConfig, MemoryBlob,
    PleAddressResolver, PlePrefetchPool, PleRowCache2Q, PleStoreError, PleTensorDescriptor,
    RandomAccessBlob, RowKey, RowWords, StreamedPleStore, TableBinding, resolve_external_overrides,
};
use rustymetal::{Array, Device, Dtype, Error, Result};
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

const NAME: &str = "per_layer_token_embd.weight";
const VALUES: [f32; 8] = [1.25, -2.5, 3.75, -4.0, 5.5, -6.25, 7.0, -8.5];

fn desc(table_id: u16, path: &Path, offset: u64, rows: usize, cols: usize) -> PleTensorDescriptor {
    PleTensorDescriptor {
        table_id,
        tensor_name: NAME.into(),
        shard_path: path.to_path_buf(),
        data_offset: offset,
        rows,
        cols,
        row_bytes: cols * 4,
        format: OffloadWeightFormat::Dense(Dtype::F32),
        scale: None,
        has_scale_tensor: false,
    }
}

fn row(table_id: u16, row_idx: u64) -> RowKey {
    RowKey { table_id, row_idx }
}

fn byte_words(data: &[f32]) -> Vec<u8> {
    data.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn assert_bits(array: &Array, shape: &[usize], want: &[f32]) {
    assert_eq!(array.shape(), shape);
    let dt = array.dtype();
    assert_eq!(
        array.to_bits().unwrap(),
        want.iter().map(|&v| dt.store(v)).collect::<Vec<_>>()
    );
}

fn refusal<T>(result: Result<T>, diagnostic: &str) {
    let error = result.err().expect("invalid PLE input was accepted");
    assert!(
        matches!(
            &error,
            Error::Format(_) | Error::Io(_) | Error::InvalidArgument(_) | Error::Unsupported(_)
        ) && error.to_string().contains(diagnostic),
        "expected {diagnostic:?}, got {error:?}"
    );
}

#[test]
fn direct_and_hashed_addressing_preserve_duplicates_and_cursor_on_refusal() {
    let bounds = BTreeMap::from([(3, 12)]);
    for vocab_size in [0, 13] {
        assert!(matches!(
            PleAddressResolver::new_validated(
                AddressingScheme::Direct1Gram {
                    table_id: 3,
                    vocab_size,
                },
                &bounds
            ),
            Err(AddressingError::InvalidConfig(_))
        ));
    }
    let missing = PleAddressResolver::new_validated(
        AddressingScheme::Direct1Gram {
            table_id: 0,
            vocab_size: 1,
        },
        &bounds,
    );
    assert_eq!(
        missing.err(),
        Some(AddressingError::UnknownTable { table_id: 0 })
    );
    let direct = PleAddressResolver::new_validated(
        AddressingScheme::Direct1Gram {
            table_id: 3,
            vocab_size: 4,
        },
        &bounds,
    )
    .unwrap();
    let mut cursor = EngramContextCursor::new();
    let got = direct
        .resolve_cursor(&mut cursor, &[3, 3, 4, u32::MAX], 2)
        .unwrap();
    assert_eq!(got, [(3, Some(3)), (3, Some(3)), (3, None), (3, None)]);
    assert!(cursor.is_empty());
    for (tokens, batch) in [(&[][..], 1), (&[1][..], 0), (&[1, 2, 3][..], 2)] {
        assert!(matches!(
            direct.resolve_cursor(&mut cursor, tokens, batch),
            Err(AddressingError::InvalidConfig(_))
        ));
        assert!(cursor.is_empty());
    }

    let config = HashedNgramConfig {
        table_id: 3,
        ngram_size: 2,
        heads_per_ngram: 1,
        compressed_vocab_size: 3,
        compression_map: vec![0, 1, u32::MAX, 1],
        multipliers: vec![1, 3],
        head_offsets: vec![5],
        head_vocab_sizes: vec![7],
    };
    let bad = AddressingScheme::HashedNgram(HashedNgramConfig {
        head_offsets: vec![u64::MAX],
        ..config.clone()
    });
    assert!(matches!(PleAddressResolver::new_validated(bad, &bounds),
        Err(AddressingError::InvalidConfig(msg)) if msg == "head range exceeds table rows"));
    let hashed =
        PleAddressResolver::new_validated(AddressingScheme::HashedNgram(config), &bounds).unwrap();
    // For tokens 1, 3, 1 the compression IDs all equal 1. BOS precedes the first token.
    assert_eq!(
        hashed.resolve_cursor(&mut cursor, &[1, 3, 1], 1).unwrap(),
        [(3, Some(6)), (3, Some(7)), (3, Some(7))]
    );
    let checkpoint = cursor;
    assert_eq!(
        hashed.resolve_cursor(&mut cursor, &[2, 4], 1),
        Err(AddressingError::TokenOutOfVocab {
            token: 4,
            vocab_size: 4
        })
    );
    assert_eq!(cursor, checkpoint);
    assert_eq!(
        hashed.resolve_cursor(&mut cursor, &[2, 1, 1], 1).unwrap(),
        [(3, None), (3, None), (3, Some(7))]
    );
}

#[test]
fn external_shard_header_validation_binds_checked_table_extents() {
    let root = TmpPath::dir("ple-shard-bounds", "model");
    let real = root.join("table.gguf");
    let alias = root.join("alias.gguf");
    let dims = vec![4, 2];
    let mut writer = GgufWriter::new(
        Vec::new(),
        &[],
        vec![TensorSpec {
            name: NAME.into(),
            ty: GgmlType::F32,
            dims,
        }],
    )
    .unwrap();
    writer.write_tensor(&byte_words(&VALUES)).unwrap();
    let good = writer.finish().unwrap();
    let hdr = parse_header(&good).unwrap();
    let tensor_name_end = good
        .windows(NAME.len())
        .position(|bytes| bytes == NAME.as_bytes())
        .unwrap()
        + NAME.len();
    let first_dim_pos = tensor_name_end + size_of::<u32>();
    let file_offset_pos = first_dim_pos + 2 * size_of::<u64>() + size_of::<u32>();
    let body_end = hdr.data_start + 32;
    let resolve = |path: &Path| {
        let mut opts = OffloadOptions::default();
        opts.push_ple_shard(path);
        resolve_external_overrides(&opts, None)
    };

    refusal(resolve(&real), "--ple: ");
    symlink(&real, &alias).unwrap();
    refusal(resolve(&alias), "--ple: ");
    let nonregular = root.join("directory");
    fs::create_dir(&nonregular).unwrap();
    let mut engram = OffloadOptions::default();
    engram.push_engram_shard(&nonregular);
    for (result, flag) in [
        (resolve(&nonregular), "--ple"),
        (resolve_external_overrides(&engram, None), "--engram"),
    ] {
        assert!(matches!(result, Err(Error::Format(msg)) if msg == format!(
            "{flag}: {}: expected a regular GGUF file", nonregular.display()
        )));
    }
    for (cut, diagnostic) in [
        (5, "version: needs 4 bytes"),
        (body_end - 1, "outside the data section"),
    ] {
        fs::write(&real, &good[..cut]).unwrap();
        refusal(resolve(&real), diagnostic);
    }
    let align = hdr.alignment as u64;
    for (pos, value, diagnostic) in [
        (first_dim_pos, i64::MAX as u64, "size overflows"),
        (file_offset_pos, 1, "not a multiple of the alignment"),
        (
            file_offset_pos,
            u64::MAX / align * align,
            "outside the data section",
        ),
    ] {
        let mut malformed = good.clone();
        malformed[pos..pos + 8].copy_from_slice(&value.to_le_bytes());
        fs::write(&real, malformed).unwrap();
        refusal(resolve(&alias), diagnostic);
    }
    fs::write(&real, &good).unwrap();
    let descriptors = resolve(&alias).unwrap();
    assert_eq!(
        descriptors,
        BTreeMap::from([(0, desc(0, &alias, hdr.data_start as u64, 2, 4))])
    );
    let mut streamed = StreamedPleStore::open(descriptors, 32, Dtype::F32, u64::MAX).unwrap();
    streamed
        .submit_step(
            &[(0, Some(1)), (0, Some(1)), (0, None)],
            1,
            3,
            4,
            Dtype::F32,
        )
        .unwrap();
    assert_bits(
        &streamed.finish_step(Device::Cpu).unwrap(),
        &[1, 3, 4],
        &[&VALUES[4..], &VALUES[4..], &[0.0; 4]].concat(),
    );
}

#[test]
fn mapped_ple_extent_checks_and_overlay_isolation_preserve_file_bytes() {
    let root = TmpPath::dir("ple-overlay-bounds", "table");
    let path = root.join("table.bin");
    let prefix = 40;
    let mut bytes = vec![0x55; prefix];
    bytes.extend(byte_words(&VALUES));
    fs::write(&path, &bytes).unwrap();
    let open =
        |off, rows, cols| PleTable::from_mapped_file(&path, off, rows, cols, GgmlType::F32, None);
    refusal(open(usize::MAX - 15, 2, 4), "byte range overflow");
    refusal(open(prefix + 1, 2, 4), "past file size");
    let a = open(prefix, 2, 4).unwrap();
    let b = open(prefix, 2, 4).unwrap();
    let alias = a.clone();
    let tokens = [1, 1, 2, u32::MAX];
    let gather = |table: &PleTable, ids: &[u32]| {
        table.gather_tokens(ids, 2, 2, 2, None, Dtype::F32, Device::Cpu)
    };
    let baseline = [&VALUES[4..], &VALUES[4..], &[0.0; 8]].concat();
    assert_bits(&gather(&a, &tokens).unwrap(), &[2, 2, 2, 2], &baseline);
    refusal(gather(&a, &[]), "positive and divisible");
    let damp = a.apply_row_damping(0, &[1], 0.5).unwrap();
    assert_eq!(damp, [(row(0, 1), None)]);
    let halved = baseline.iter().map(|&v| v * 0.5).collect::<Vec<_>>();
    assert_bits(&gather(&alias, &tokens).unwrap(), &[2, 2, 2, 2], &halved);
    assert_bits(&gather(&b, &tokens).unwrap(), &[2, 2, 2, 2], &baseline);

    for (rows, scale, diagnostic) in [
        (&[0, 0][..], 0.0, "without duplicates"),
        (&[0, 2][..], 0.0, "row 2 out of range"),
        (&[0][..], f32::NAN, "finite"),
    ] {
        refusal(a.apply_row_damping(0, rows, scale), diagnostic);
        assert_eq!(a.overlay_len(), 1);
        assert_bits(&gather(&a, &tokens).unwrap(), &[2, 2, 2, 2], &halved);
    }
    assert!(a.apply_row_damping(0, &[], 0.0).unwrap().is_empty());
    let muted = alias.apply_row_damping(0, &[1], 0.0).unwrap();
    assert_bits(&gather(&a, &tokens).unwrap(), &[2, 2, 2, 2], &[0.0; 16]);
    a.restore_row_overlay(&muted);
    assert_bits(&gather(&alias, &tokens).unwrap(), &[2, 2, 2, 2], &halved);
    alias.restore_row_overlay(&damp);
    assert_eq!(a.overlay_len(), 0);
    assert_bits(&gather(&a, &tokens).unwrap(), &[2, 2, 2, 2], &baseline);
    assert_eq!(fs::read(path).unwrap(), bytes);
}

#[test]
fn tiny_2q_caches_handle_oversize_rows_duplicates_and_protected_demotion() {
    let dt = Dtype::F32;
    let words = |values| RowWords::from_f32_slice(values, dt).unwrap();
    let a = row(0, 1);
    let b = row(1, 1);
    let c = row(1, 2);
    for cap in [0, 1, 3] {
        let mut cache = PleRowCache2Q::new(cap, dt).unwrap();
        cache.insert_sorted_misses([(a, words(&[])), (b, words(&[1.0]))]);
        assert_eq!(
            (cache.len(), cache.bytes_used(), cache.protected_bytes()),
            (0, 0, 0)
        );
        assert_eq!(cache.get(b), None);
        assert_eq!(cache.misses(), 1);
    }

    let mut cache = PleRowCache2Q::new(4, dt).unwrap();
    cache.insert_sorted_misses([(a, words(&[1.0])), (a, words(&[2.0]))]);
    assert_eq!(cache.get(a), Some(&words(&[1.0])));
    assert_eq!((cache.bytes_used(), cache.protected_bytes()), (4, 0));
    cache.insert_sorted_misses([(b, words(&[2.0]))]);
    assert_eq!(cache.peek(&a), None);
    assert_eq!(cache.peek(&b), Some(&words(&[2.0])));

    let mut cache = PleRowCache2Q::new(8, dt).unwrap();
    cache.insert_sorted_misses([(a, words(&[1.0])), (b, words(&[2.0]))]);
    assert_eq!(cache.get(a), Some(&words(&[1.0])));
    assert_eq!(cache.protected_bytes(), 4);
    assert_eq!(cache.get(b), Some(&words(&[2.0])));
    assert_eq!(cache.protected_bytes(), 4);
    cache.insert_sorted_misses([(c, words(&[3.0]))]);
    assert_eq!(
        (cache.len(), cache.bytes_used(), cache.protected_bytes()),
        (2, 8, 4)
    );
    assert_eq!(cache.peek(&a), None);
    assert_eq!(cache.peek(&b), Some(&words(&[2.0])));
    assert!(cache.invalidate(b));
    assert!(!cache.invalidate(b));
    assert_eq!(
        (cache.len(), cache.bytes_used(), cache.protected_bytes()),
        (1, 4, 0)
    );
}

#[test]
fn streamed_overlay_changes_isolate_same_row_in_other_tables_and_pending_batches() {
    let root = TmpPath::dir("ple-two-table-overlay", "rows");
    let path = root.join("table.bin");
    fs::write(&path, byte_words(&VALUES)).unwrap();
    let descriptors = BTreeMap::from([(0, desc(0, &path, 0, 2, 2)), (1, desc(1, &path, 16, 2, 2))]);
    let mut store = StreamedPleStore::open(
        descriptors,
        rustymetal::ple_store::ShardedRowCache::min_active_budget_bytes(),
        Dtype::F32,
        u64::MAX,
    )
    .unwrap();
    let reqs = [(0, Some(1)), (1, Some(1))];
    let expected = [&VALUES[2..4], &VALUES[6..8]].concat();
    store.submit_step(&reqs, 1, 1, 4, Dtype::F32).unwrap();
    assert_bits(
        &store.finish_step(Device::Cpu).unwrap(),
        &[1, 1, 4],
        &expected,
    );
    for table in 0..=1 {
        assert!(store.cache_contains(&row(table, 1)));
    }

    store.submit_step(&reqs, 1, 1, 4, Dtype::F32).unwrap();
    let undo = store.apply_overlay(1, &[1], 0.0).unwrap();
    assert!(store.cache_contains(&row(0, 1)));
    assert!(!store.cache_contains(&row(1, 1)));
    assert_bits(
        &store.finish_step(Device::Cpu).unwrap(),
        &[1, 1, 4],
        &expected,
    );
    assert!(!store.cache_contains(&row(1, 1)));

    let repeated = [reqs, reqs].concat();
    store.submit_step(&repeated, 1, 2, 4, Dtype::F32).unwrap();
    store.restore_overlay(&undo);
    let muted = [&VALUES[2..4], &[0.0; 2]].concat();
    assert_bits(
        &store.finish_step(Device::Cpu).unwrap(),
        &[1, 2, 4],
        &muted.repeat(2),
    );
    store.submit_step(&reqs, 1, 1, 4, Dtype::BF16).unwrap();
    assert_bits(
        &store.finish_step(Device::Cpu).unwrap(),
        &[1, 1, 4],
        &expected,
    );
    assert_eq!(store.overlay_len(), 0);
    assert_eq!(fs::read(path).unwrap(), byte_words(&VALUES));
}

struct TracedBlob {
    inner: MemoryBlob,
    offsets: Mutex<Vec<u64>>,
}

impl RandomAccessBlob for TracedBlob {
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        self.offsets.lock().unwrap().push(offset);
        self.inner.read_exact_at(offset, dst)
    }
}

#[test]
fn prefetch_validates_before_reads_then_deduplicates_misses_even_with_zero_cache() {
    let trace = Arc::new(TracedBlob {
        inner: MemoryBlob::new(byte_words(&VALUES), "fixture"),
        offsets: Mutex::new(Vec::new()),
    });
    let binding = |table_id, offset, cols| TableBinding {
        desc: desc(table_id, &PathBuf::from("fixture.gguf"), offset, 2, cols),
        blob: trace.clone(),
    };
    let bindings = BTreeMap::from([(0, binding(0, 0, 4)), (1, binding(1, u64::MAX - 15, 4))]);
    let mut cache = PleRowCache2Q::new(0, Dtype::F32).unwrap();
    let mut pool = PlePrefetchPool::with_workers(1).unwrap();
    assert!(matches!(
        pool.submit_step(&bindings, &cache, &[(0, Some(0)), (1, Some(1))], 1, 8),
        Err(PleStoreError::DimensionOverflow {
            table_id: 1,
            row: 1,
            ..
        })
    ));
    assert!(matches!(
        pool.submit_step(&bindings, &cache, &[(0, Some(0)), (0, Some(2))], 1, 8),
        Err(PleStoreError::RowOutOfRange { row: 2, rows: 2 })
    ));
    assert!(matches!(
        pool.submit_step(&bindings, &cache, &[(2, None)], 1, 4),
        Err(PleStoreError::UnknownTable { table_id: 2 })
    ));
    assert!(matches!(
        pool.submit_step(&bindings, &cache, &[], 1, 4),
        Err(PleStoreError::DimensionOverflow { .. })
    ));
    assert!(trace.offsets.lock().unwrap().is_empty());
    assert_eq!(pool.inflight_batch_id(), None);

    let reqs = [(0, Some(1)), (0, Some(0)), (0, Some(1)), (0, None)];
    assert_eq!(pool.submit_step(&bindings, &cache, &reqs, 4, 4).unwrap(), 1);
    assert_bits(
        &pool
            .finish_step(&mut cache, &[2, 2, 4], Device::Cpu)
            .unwrap(),
        &[2, 2, 4],
        &[&VALUES[4..], &VALUES[..4], &VALUES[4..], &[0.0; 4]].concat(),
    );
    assert_eq!(*trace.offsets.lock().unwrap(), [0, 16]);
    assert_eq!((cache.len(), cache.bytes_used(), cache.hits()), (0, 0, 0));
}

struct BlockOnce {
    inner: MemoryBlob,
    channels: Mutex<Option<(mpsc::Sender<u64>, mpsc::Receiver<()>)>>,
}

impl RandomAccessBlob for BlockOnce {
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        if let Some((in_read, release)) = self.channels.lock().unwrap().take() {
            in_read.send(offset).unwrap();
            release
                .recv_timeout(Duration::from_secs(10))
                .map_err(|err| Error::Io(err.to_string()))?;
        }
        self.inner.read_exact_at(offset, dst)
    }
}

#[test]
fn cancelled_prefetch_discards_inflight_reads_and_reuses_worker() {
    let (in_read_tx, in_read) = mpsc::channel();
    let (release, release_rx) = mpsc::channel();
    let blob = BlockOnce {
        inner: MemoryBlob::new(byte_words(&VALUES), "fixture"),
        channels: Mutex::new(Some((in_read_tx, release_rx))),
    };
    let bindings = BTreeMap::from([(
        0,
        TableBinding {
            desc: desc(0, Path::new("fixture.gguf"), 0, 2, 4),
            blob: Arc::new(blob),
        },
    )]);
    let mut cache = PleRowCache2Q::new(16, Dtype::F32).unwrap();
    let mut pool = PlePrefetchPool::with_workers(1).unwrap();
    let first = pool
        .submit_step(&bindings, &cache, &[(0, Some(1)), (0, Some(1))], 2, 4)
        .unwrap();
    assert_eq!(in_read.recv_timeout(Duration::from_secs(10)).unwrap(), 16);
    assert!(
        matches!(pool.submit_step(&bindings, &cache, &[(0, Some(0))], 1, 4),
        Err(PleStoreError::BatchAlreadyInFlight { batch_id }) if batch_id == first)
    );
    let cancelled = std::thread::spawn(move || {
        pool.cancel_and_drain();
        pool
    });
    release.send(()).unwrap();
    let mut pool = cancelled.join().unwrap();
    assert_eq!(pool.inflight_batch_id(), None);
    assert!(
        matches!(pool.finish_step(&mut cache, &[1, 2, 4], Device::Cpu),
        Err(PleStoreError::Backend(Error::InvalidArgument(msg))) if msg.contains("without active batch"))
    );
    assert!(cache.is_empty());
    let next = pool
        .submit_step(&bindings, &cache, &[(0, Some(0))], 1, 4)
        .unwrap();
    assert_eq!(next, first + 1);
    assert_bits(
        &pool
            .finish_step(&mut cache, &[1, 1, 4], Device::Cpu)
            .unwrap(),
        &[1, 1, 4],
        &VALUES[..4],
    );
    assert!(cache.contains_key(&row(0, 0)));
    assert!(!cache.contains_key(&row(0, 1)));
}

#[test]
fn truncated_pread_preserves_warm_rows_and_never_caches_partial_batch() {
    let path = TmpPath::new("ple-truncated-pread", "table.bin");
    let words = byte_words(&VALUES);
    fs::write(&path, &words).unwrap();
    let descriptors = BTreeMap::from([(0, desc(0, &path, 0, 4, 2))]);
    let mut store = StreamedPleStore::open(
        descriptors,
        rustymetal::ple_store::ShardedRowCache::min_active_budget_bytes(),
        Dtype::F32,
        u64::MAX,
    )
    .unwrap();
    let submit = |store: &mut StreamedPleStore, reqs: &[(u16, Option<u64>)]| {
        store
            .submit_step(reqs, 1, reqs.len(), 2, Dtype::F32)
            .unwrap();
    };
    submit(&mut store, &[(0, Some(0))]);
    assert_bits(
        &store.finish_step(Device::Cpu).unwrap(),
        &[1, 1, 2],
        &VALUES[..2],
    );

    fs::File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(31)
        .unwrap();
    let batch = [(0, Some(1)), (0, Some(3)), (0, Some(0))];
    submit(&mut store, &batch);
    refusal(
        store.finish_step(Device::Cpu),
        "truncated read at offset 24 (expected 8 bytes)",
    );
    assert!(!store.has_pending());
    assert!(store.cache_contains(&row(0, 0)));
    assert!(!store.cache_contains(&row(0, 1)));
    assert!(!store.cache_contains(&row(0, 3)));
    refusal(store.finish_step(Device::Cpu), "without pending_shape");

    fs::write(&path, words).unwrap();
    submit(&mut store, &batch);
    assert_bits(
        &store.finish_step(Device::Cpu).unwrap(),
        &[1, 3, 2],
        &[&VALUES[2..4], &VALUES[6..8], &VALUES[..2]].concat(),
    );
}
