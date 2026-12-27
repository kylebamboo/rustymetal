use super::synthetic_page;
use crate::tmp_path::TmpPath;
use reference::rng::Rng;
use reference::tq4::CodeWidth;
use rustymetal::kvcache::lru_dual::{DualLruConfig, LayerDualLru, PagePinTable};
use rustymetal::serve::spill_arena::{KvSpillConfig, SpillArena, StagedPage};
use std::fs::{self, OpenOptions};
use std::os::unix::fs::FileExt;
use std::time::{Duration, Instant};

#[test]
fn corrupt_nvme_records_fail_closed_then_recover_with_a_new_generation() {
    let page = synthetic_page(&mut Rng::new(812), 1, 64, false);
    let expected = page.serialize();
    let replacement = synthetic_page(&mut Rng::new(813), 1, 64, false);
    let expected_replacement = replacement.serialize();
    assert_ne!(expected, expected_replacement);
    const LIVE: u32 = 11;
    const DAMAGED: u32 = 12;
    const GENERATION: u32 = 7;
    const HEADER_BYTES: u64 = 16;
    for damage in [
        "magic",
        "page id",
        "generation",
        "width",
        "short header",
        "short payload",
    ] {
        let dir = TmpPath::dir("spill-damaged-record", "slabs");
        let arena = SpillArena::new(&KvSpillConfig {
            spill_dir: Some(dir.to_path_buf()),
            gpu_pages: Some(2),
            transcode_v2b: false,
            ..KvSpillConfig::default()
        })
        .unwrap();
        for id in [LIVE, DAMAGED] {
            arena.spill_page(0, id, GENERATION, &page).unwrap();
        }
        assert_eq!(arena.slab_count(), 1);
        assert_eq!(
            arena.read_page(0, DAMAGED, GENERATION).unwrap().payload,
            expected,
            "{damage}: precondition"
        );
        let slab = fs::read_dir(&*dir).unwrap().next().unwrap().unwrap().path();
        let file = OpenOptions::new().write(true).open(slab).unwrap();
        let offset = HEADER_BYTES + expected.len() as u64;
        match damage {
            "magic" => file.write_all_at(&0u32.to_le_bytes(), offset).unwrap(),
            "page id" => file.write_all_at(&LIVE.to_le_bytes(), offset + 4).unwrap(),
            "generation" => file
                .write_all_at(&(GENERATION + 1).to_le_bytes(), offset + 8)
                .unwrap(),
            "width" => file
                .write_all_at(&[CodeWidth::Two as u8], offset + 12)
                .unwrap(),
            "short header" => file.set_len(offset + HEADER_BYTES - 1).unwrap(),
            "short payload" => file.set_len(2 * offset - 1).unwrap(),
            _ => unreachable!(),
        }
        drop(file);

        assert!(
            arena.read_page(0, DAMAGED, GENERATION).is_none(),
            "{damage}"
        );
        let mut lru = LayerDualLru::new(
            0,
            DualLruConfig {
                gpu_pages: 2,
                ..DualLruConfig::default()
            },
            PagePinTable::default(),
        );
        let ids = [LIVE, DAMAGED];
        let decision = match lru.decision_from_gpu(&ids, 1, &[1], &[0]) {
            Ok(decision) => decision,
            Err(err) => panic!("{damage}: decision_from_gpu failed: {err}"),
        };
        assert_eq!(decision.cold_faults, [DAMAGED]);
        assert_eq!(decision.deferred_prefetch, [LIVE]);
        arena.dispatch_prefetch(1, vec![(0, DAMAGED, GENERATION), (0, LIVE, GENERATION)]);
        let staged = arena.await_step_barrier(1);
        let [good] = staged.as_slice() else {
            panic!(
                "{damage}: expected only the intact neighbor, staged {} records",
                staged.len()
            );
        };
        assert_eq!(good.page_id, LIVE, "{damage}");
        assert_eq!(good.payload, expected, "{damage}");
        lru.commit_step_barrier(&ids, &decision, &[good.page_id]);
        assert_eq!(lru.resident_pages(), [LIVE], "{damage}: ghost residency");

        let next = arena.invalidate_page(DAMAGED);
        assert_eq!(next, GENERATION + 1);
        arena.spill_page(0, DAMAGED, next, &replacement).unwrap();
        assert!(
            arena.read_page(0, DAMAGED, GENERATION).is_none(),
            "{damage}"
        );
        arena.dispatch_prefetch(2, vec![(0, DAMAGED, GENERATION), (0, DAMAGED, next)]);
        let staged = arena.await_step_barrier(2);
        let [recovered] = staged.as_slice() else {
            panic!(
                "{damage}: expected one recovered record, staged {}",
                staged.len()
            );
        };
        assert_eq!(
            (recovered.page_id, recovered.generation, recovered.v_width),
            (DAMAGED, next, CodeWidth::Four)
        );
        assert_eq!(recovered.payload, expected_replacement, "{damage}");
        lru.commit_step_barrier(&ids, &decision, &[recovered.page_id]);
        assert_eq!(lru.resident_pages(), [LIVE, DAMAGED], "{damage}");
        drop(arena);
        assert_eq!(fs::read_dir(&*dir).unwrap().count(), 0, "{damage}");
    }
}

#[test]
fn nondeterministic_prefetch_discards_delayed_steps_after_watermark_jump() {
    let page = synthetic_page(&mut Rng::new(260), 2, 128, false);
    let bytes = page.serialize();
    let arena = SpillArena::new(&KvSpillConfig {
        gpu_pages: Some(2),
        deterministic: false,
        transcode_v2b: false,
        ..KvSpillConfig::default()
    })
    .unwrap();
    arena.spill_page(0, 9, 0, &page).unwrap();
    for round in 0..8 {
        let base = round * 128;
        arena.set_test_jitter_us(1_000);
        // Retire the range before submitting work, so even a fast worker must discard it.
        let watermark = base + 64;
        assert!(arena.await_step_barrier(watermark).is_empty());
        for step in base..watermark {
            arena.dispatch_prefetch(step, vec![(0, 9, 0); 2]);
            assert!(
                arena.await_step_barrier(step).is_empty(),
                "retired step {step}"
            );
        }

        // Also dispatch a burst before skipping its barriers, as in fast decode.
        for step in watermark + 1..watermark + 17 {
            arena.dispatch_prefetch(step, vec![(0, 9, 0); 2]);
        }
        assert!(arena.await_step_barrier(watermark + 17).is_empty());
        arena.set_test_jitter_us(0);

        // Wait for a fresh result from the FIFO worker to prove it has drained the burst.
        // Each probe uses a new ID because a miss retires the probed step as well.
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut probe = watermark + 17;
        let completion = loop {
            assert!(
                Instant::now() < deadline && probe < base + 127,
                "prefetch worker stalled"
            );
            probe += 1;
            arena.dispatch_prefetch(probe, vec![(0, 9, 0)]);
            std::thread::sleep(Duration::from_millis(10));
            let pages = arena.await_step_barrier(probe);
            if !pages.is_empty() {
                break pages;
            }
        };
        let [
            StagedPage {
                page_id: 9,
                generation: 0,
                payload,
                ..
            },
        ] = completion.as_slice()
        else {
            panic!("unexpected fresh prefetch: {completion:?}");
        };
        assert_eq!(payload, &bytes);
        for step in base..probe {
            assert!(
                arena.await_step_barrier(step).is_empty(),
                "replayed retired step {step}"
            );
        }
        assert_eq!(
            arena.live_bytes(),
            bytes.len(),
            "arena grew after round {round}"
        );
        assert_eq!(arena.slab_count(), 0);
    }
    assert_eq!(arena.invalidate_page(9), 1);
    assert_eq!(arena.live_bytes(), 0);
}

#[test]
fn spill_directory_symlink_and_non_directory_target() {
    use std::os::unix::fs::symlink;

    let root = TmpPath::dir("spill-dir-boundaries", "paths");
    let real_dir = root.join("real");
    fs::create_dir(&real_dir).unwrap();
    let marker = root.join("ordinary-file");
    fs::write(&marker, b"preserve this file").unwrap();
    let linked_dir = root.join("dir-link");
    let linked_file = root.join("file-link");
    symlink(&real_dir, &linked_dir).unwrap();
    symlink(&marker, &linked_file).unwrap();
    let page = synthetic_page(&mut Rng::new(91), 1, 64, false);
    let config = |path| KvSpillConfig {
        spill_dir: Some(path),
        transcode_v2b: false,
        ..KvSpillConfig::default()
    };

    let arena = SpillArena::new(&config(linked_dir.clone())).unwrap();
    arena.spill_page(0, 5, 0, &page).unwrap();
    assert_eq!(fs::read_dir(&real_dir).unwrap().count(), 1);
    assert_eq!(arena.read_page(0, 5, 0).unwrap().payload, page.serialize());
    drop(arena);
    assert_eq!(fs::read_dir(&real_dir).unwrap().count(), 0);
    assert!(fs::symlink_metadata(linked_dir).unwrap().is_symlink());

    for path in [linked_file, marker.join("slabs")] {
        let arena = SpillArena::new(&config(path)).unwrap();
        let err = arena.spill_page(0, 5, 0, &page).unwrap_err();
        assert!(matches!(err, rustymetal::Error::Io(_)), "{err}");
        assert!(err.to_string().contains("kv spill dir"), "{err}");
        assert!(!arena.has_page(0, 5, 0));
        assert_eq!(arena.live_bytes(), 0);
        assert_eq!(arena.slab_count(), 0);
    }
    assert_eq!(fs::read(marker).unwrap(), b"preserve this file");
}

#[cfg(target_os = "macos")]
#[test]
fn nondeterministic_retired_payload_memory_stays_bounded() {
    use std::process::Command;

    const CHILD: &str = "RUSTYMETAL_TEST_SPILL_RSS_CHILD";
    if std::env::var_os(CHILD).is_none() {
        // Metal allocations from the other serve tests must not contribute to the RSS signal.
        let (_, module) = module_path!().split_once("::").unwrap();
        let test_name = format!("{module}::nondeterministic_retired_payload_memory_stays_bounded");
        let child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &test_name, "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&child.stdout);
        let stderr = String::from_utf8_lossy(&child.stderr);
        assert!(
            child.status.success() && stdout.contains("1 passed"),
            "{stdout}\n{stderr}"
        );
    } else {
        check_retired_payload_rss();
    }
}

#[cfg(target_os = "macos")]
fn check_retired_payload_rss() {
    use std::process::Command;

    fn rss_kib() -> u64 {
        let out = Command::new("ps")
            .args(["-o", "rss=", "-p", &std::process::id().to_string()])
            .output()
            .unwrap();
        assert!(out.status.success());
        String::from_utf8(out.stdout)
            .unwrap()
            .trim()
            .parse()
            .unwrap()
    }

    const JOBS: u64 = 512;
    const BUDGET_KIB: u64 = 24 * 1024;
    let page = synthetic_page(&mut Rng::new(615), 8, 256, false);
    assert!(JOBS * page.byte_len() as u64 > BUDGET_KIB * 1024 * 2);
    let arena = SpillArena::new(&KvSpillConfig {
        deterministic: false,
        transcode_v2b: false,
        ..KvSpillConfig::default()
    })
    .unwrap();
    arena.spill_page(0, 4, 0, &page).unwrap();
    arena.set_test_jitter_us(400);
    let baseline = rss_kib();
    assert!(arena.await_step_barrier(JOBS).is_empty());
    // A later call for a smaller step must not move the watermark backwards.
    assert!(arena.await_step_barrier(0).is_empty());
    for step in 1..=JOBS {
        arena.dispatch_prefetch(step, vec![(0, 4, 0)]);
    }

    // No barriers during this interval: they would reap stale payloads and hide staging retention.
    let mut peak = baseline;
    let measure_until = Instant::now() + Duration::from_secs(1);
    while Instant::now() < measure_until {
        peak = peak.max(rss_kib());
        std::thread::sleep(Duration::from_millis(25));
    }
    assert!(
        peak <= baseline + BUDGET_KIB,
        "RSS grew by {} KiB while processing only retired steps, budget {BUDGET_KIB} KiB",
        peak - baseline
    );
    assert!(
        arena.await_step_barrier(JOBS).is_empty(),
        "late payload reached the retired watermark"
    );
    let deadline = Instant::now() + Duration::from_secs(5);
    for step in JOBS + 1.. {
        assert!(
            Instant::now() < deadline,
            "worker did not reach the fresh sentinel"
        );
        arena.dispatch_prefetch(step, vec![(0, 4, 0)]);
        std::thread::sleep(Duration::from_millis(10));
        let staged = arena.await_step_barrier(step);
        if let [fresh] = staged.as_slice() {
            assert_eq!(fresh.payload, page.serialize());
            break;
        }
        assert!(staged.is_empty(), "fresh step delivered multiple payloads");
    }
}
