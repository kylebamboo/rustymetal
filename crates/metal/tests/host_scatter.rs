//! Host scatter integration tests through the public backend interface.
//!
//! On Linux, pass `-- --include-ignored --nocapture` on an io_uring-capable host to exercise
//! the native tier and print the backend selected for the fixture.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "../../rustymetal/tests/support/tmp_path.rs"]
mod tmp_path;

use metal::sys::scatter::{
    AlignedDiskRead, DEFAULT_WAVE_SLOTS, DIRECT_ALIGN, ScatterBackendKind, open_pread_pool_fallback,
};
use std::collections::BTreeSet;
use std::io::{self, ErrorKind};
use std::panic::{AssertUnwindSafe, catch_unwind, panic_any};
use tmp_path::TmpPath;

const EOF_BYTES: usize = 137;

fn fixture(read_count: usize) -> (TmpPath, Vec<u8>, Vec<AlignedDiskRead>) {
    let len = (read_count - 1) * DIRECT_ALIGN + EOF_BYTES;
    let mut data: Vec<u8> = (0..len).map(|i| ((i * 73) ^ (i >> 5)) as u8).collect();
    // Tag each block so index or offset mix-ups cannot pass on repeating bytes.
    for (page, block) in data.chunks_mut(DIRECT_ALIGN).enumerate() {
        block[..4].copy_from_slice(&(page as u32).to_le_bytes());
    }
    let path = TmpPath::new("rustymetal-host-scatter", "shard.bin");
    std::fs::write(&path, &data).unwrap();
    // Descending offsets within each wave exercise the original index mapping.
    let reads = (0..read_count)
        .step_by(DEFAULT_WAVE_SLOTS)
        .flat_map(|start| (start..(start + DEFAULT_WAVE_SLOTS).min(read_count)).rev())
        .map(|page| AlignedDiskRead {
            file_idx: 0,
            flags_reserved: 0,
            aligned_len: DIRECT_ALIGN as u32,
            aligned_offset: (page * DIRECT_ALIGN) as u64,
        })
        .collect();
    (path, data, reads)
}

fn check_slot(reads: &[AlignedDiskRead], data: &[u8], seen: &mut [bool], idx: usize, bytes: &[u8]) {
    assert!(idx < reads.len(), "callback index {idx} out of range");
    assert!(!seen[idx], "duplicate callback for index {idx}");
    seen[idx] = true;
    let offset = reads[idx].aligned_offset as usize;
    let expected = &data[offset..(offset + DIRECT_ALIGN).min(data.len())];
    assert_eq!(
        bytes.len(),
        expected.len(),
        "callback length at index {idx}"
    );
    assert!(
        bytes == expected,
        "callback bytes differ at index {idx}, offset {offset}"
    );
}

#[cfg(any(
    all(
        target_os = "linux",
        target_env = "gnu",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ),
    all(target_os = "windows", target_env = "msvc", target_arch = "x86_64"),
))]
#[cfg_attr(
    target_os = "linux",
    ignore = "requires native io_uring on the host and test filesystem"
)]
#[test]
fn native_scatter_rejects_callback_reentry_across_257_reads() {
    use metal::sys::scatter::open_scatter_backend;

    let (path, data, reads) = fixture(257);
    let backend = open_scatter_backend(&[path.to_path_buf()]).expect("open native scatter backend");
    let kind = backend.kind();
    eprintln!("selected scatter backend {kind:?}");
    #[cfg(target_os = "linux")]
    assert!(
        matches!(
            kind,
            ScatterBackendKind::IoUringFixed | ScatterBackendKind::IoUringRead
        ),
        "native io_uring unavailable on the fixture, selected {kind:?}"
    );
    #[cfg(target_os = "windows")]
    assert!(matches!(
        kind,
        ScatterBackendKind::WinIocpUnbuffered | ScatterBackendKind::WinIocpBuffered
    ));

    let mut seen = vec![false; reads.len()];
    let mut first_callback = true;
    let mut nested_callbacks = 0;
    backend
        .read_scatter(&reads, &mut |idx, bytes| {
            if first_callback {
                first_callback = false;
                assert_eq!(backend.kind(), kind);
                let err = backend
                    .read_scatter(&reads[..1], &mut |_, _| {
                        nested_callbacks += 1;
                        Ok(())
                    })
                    .expect_err("valid nested scatter read must be refused");
                assert_eq!(err.kind(), ErrorKind::ResourceBusy);
                assert_eq!(backend.kind(), kind);
            }
            check_slot(&reads, &data, &mut seen, idx, bytes);
            Ok(())
        })
        .unwrap();
    assert_eq!(nested_callbacks, 0);
    assert_eq!(backend.kind(), kind);
    assert!(
        seen.iter().all(|&called| called),
        "outer batch missed a callback"
    );
}

enum CallbackAbort {
    Error,
    Panic,
}

struct InjectedCallbackPanic;

fn check_pool_retry(abort: CallbackAbort) {
    const ABORT_MESSAGE: &str = "injected second-wave callback error";
    let (path, data, mut reads) = fixture(DEFAULT_WAVE_SLOTS * 2 + 1);
    let backend = open_pread_pool_fallback(&[path.to_path_buf()]).unwrap();
    assert_eq!(backend.kind(), ScatterBackendKind::LinuxPreadPool);

    let mut seen = vec![false; reads.len()];
    let mut callback_count = 0;
    // Retain addresses as integers to check which buffers later callbacks expose.
    let mut first_wave_slots = BTreeSet::new();
    let result = catch_unwind(AssertUnwindSafe(|| {
        backend.read_scatter(&reads, &mut |idx, bytes| {
            check_slot(&reads, &data, &mut seen, idx, bytes);
            callback_count += 1;
            let slot = bytes.as_ptr() as usize;
            if callback_count <= DEFAULT_WAVE_SLOTS {
                assert!(idx < DEFAULT_WAVE_SLOTS, "wave one returned index {idx}");
                assert!(
                    first_wave_slots.insert(slot),
                    "wave one reused a slot at index {idx}"
                );
            } else if callback_count == DEFAULT_WAVE_SLOTS + 1 {
                assert!((DEFAULT_WAVE_SLOTS..2 * DEFAULT_WAVE_SLOTS).contains(&idx));
                assert!(first_wave_slots.contains(&slot), "wave two used a new slot");
                match abort {
                    CallbackAbort::Error => return Err(io::Error::other(ABORT_MESSAGE)),
                    CallbackAbort::Panic => panic_any(InjectedCallbackPanic),
                }
            }
            Ok(())
        })
    }));
    match abort {
        CallbackAbort::Error => {
            let err = result
                .expect("error callback must return")
                .expect_err("callback error must propagate");
            assert_eq!(err.kind(), ErrorKind::Other);
            assert_eq!(err.to_string(), ABORT_MESSAGE);
        }
        CallbackAbort::Panic => {
            let payload = result.expect_err("callback panic must unwind");
            assert!(
                payload.is::<InjectedCallbackPanic>(),
                "unexpected panic during scatter"
            );
        }
    }
    assert_eq!(
        callback_count,
        DEFAULT_WAVE_SLOTS + 1,
        "callback ran after the injected abort"
    );

    // Change which block belongs to every callback index, including moving the short EOF block.
    reads.rotate_right(1);
    seen.fill(false);
    backend
        .read_scatter(&reads, &mut |idx, bytes| {
            check_slot(&reads, &data, &mut seen, idx, bytes);
            assert!(
                first_wave_slots.contains(&(bytes.as_ptr() as usize)),
                "retry used a slot outside the first {DEFAULT_WAVE_SLOTS} slots at index {idx}"
            );
            Ok(())
        })
        .unwrap();
    assert!(seen.iter().all(|&called| called), "retry missed a callback");
}

#[test]
fn pool_second_wave_callback_error_stops_callbacks_and_reuses_slots() {
    check_pool_retry(CallbackAbort::Error);
}

#[test]
fn pool_second_wave_callback_panic_stops_callbacks_and_reuses_slots() {
    check_pool_retry(CallbackAbort::Panic);
}
