//! Process-wide allocation trace for the parallel Q4_K slab boundary.

use crate::tmp_path::TmpPath;
use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

pub(crate) const WIDTH: usize = 2_556_416;
pub(crate) const RAW_ROW_BYTES: usize = WIDTH * 2;
const DECODED_ROW_BYTES: usize = WIDTH * 4;
const ENCODED_ROW_BYTES: usize = WIDTH / 256 * 144;
const MAX_PAYLOAD: usize = 64 * 1024 * 1024;

pub(crate) fn isolated(run: impl FnOnce(usize)) {
    const CHILD_ROWS: &str = "RUSTYMETAL_PARALLEL_SLAB_TRACE_ROWS";
    if let Ok(rows) = std::env::var(CHILD_ROWS) {
        run(rows.parse().unwrap());
        // Each scoped worker initializes Rust/libSystem bookkeeping. Measure it in this
        // same process and toolchain so even a small encoder allocation is detectable.
        eprintln!("slab-trace control");
        std::thread::scope(|scope| {
            let workers: [_; 4] = std::array::from_fn(|_| scope.spawn(|| {}));
            for worker in workers {
                worker.join().unwrap();
            }
        });
        eprintln!("slab-trace control returned");
        return;
    }

    let work = TmpPath::dir("rmx_slab_cap", "allocator");
    let dylib = work.join("trace.dylib");
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/quantize_suite/slab_alloc_trace.c");
    let compile = Command::new("cc")
        .args(["-dynamiclib", "-fno-builtin", "-Wall", "-Wextra", "-Werror"])
        .arg(source)
        .arg("-o")
        .arg(&dylib)
        .output()
        .unwrap();
    assert!(
        compile.status.success(),
        "allocator trace compilation failed: {}",
        String::from_utf8_lossy(&compile.stderr)
    );

    let exe = std::env::current_exe().unwrap();
    for rows in [4, 5] {
        let output = Command::new(&exe)
            .env(CHILD_ROWS, rows.to_string())
            .env("DYLD_INSERT_LIBRARIES", &dylib)
            .args([
                "--exact",
                "slab_cap::parallel_q4k_slab_payload",
                "--nocapture",
            ])
            .output()
            .unwrap();
        let trace = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "{rows}-row allocator child failed: {}\n{trace}",
            String::from_utf8_lossy(&output.stdout)
        );
        assert_trace(rows, &trace);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Allocation {
    thread: usize,
    old: usize,
    new: usize,
    bytes: usize,
}

fn until<'a>(lines: &mut impl Iterator<Item = &'a str>, marker: &str) -> Vec<Allocation> {
    let mut events = Vec::new();
    for line in lines {
        if line == marker {
            return events;
        }
        assert!(
            !line.starts_with("slab-trace "),
            "expected {marker}, got {line}"
        );
        if let Some(args) = line.strip_prefix("slab-alloc ") {
            let mut values = args
                .split_ascii_whitespace()
                .map(|part| part.parse().unwrap());
            let [thread, old, new, bytes] = std::array::from_fn(|_| values.next().unwrap());
            assert!(values.next().is_none(), "malformed event: {line}");
            events.push(Allocation {
                thread,
                old,
                new,
                bytes,
            });
        }
    }
    panic!("missing {marker}");
}

fn worker_requests(owner: usize, events: &[Allocation]) -> Vec<Vec<usize>> {
    let mut workers = BTreeMap::<_, Vec<_>>::new();
    for event in events {
        if event.thread != owner && event.new != 0 {
            workers.entry(event.thread).or_default().push(event.bytes);
        }
    }
    let mut requests: Vec<_> = workers.into_values().collect();
    requests.sort_unstable();
    requests
}

fn assert_trace(rows: usize, trace: &str) {
    let mut lines = trace.lines().skip_while(|line| *line != "slab-trace input");
    assert_eq!(
        lines.next(),
        Some("slab-trace input"),
        "{rows}-row trace missing"
    );
    let raw_events = until(&mut lines, "slab-trace visit 4");
    let [raw] = raw_events.as_slice() else {
        panic!("{rows} rows: expected one BF16 input allocation, got {raw_events:?}");
    };
    assert_eq!(raw.bytes, 4 * RAW_ROW_BYTES);
    assert_eq!(raw.old, 0);
    assert_ne!(raw.new, 0);

    let expected_slabs: &[usize] = if rows == 4 { &[4] } else { &[4, 1] };
    let mut parallel_workers = Vec::new();
    for &slab in expected_slabs {
        if slab == 1 {
            let between = until(&mut lines, "slab-trace visit 1");
            assert!(
                between.is_empty(),
                "the tail must reuse the retained BF16 input buffer"
            );
        }
        let events = until(&mut lines, "slab-trace returned");
        assert_payload(rows, slab, *raw, &events);
        let workers = worker_requests(raw.thread, &events);
        if slab == 4 {
            parallel_workers = workers;
        } else {
            assert!(
                workers.is_empty(),
                "single-row tail started workers: {workers:?}"
            );
        }
    }
    assert_eq!(
        until(&mut lines, "slab-trace released"),
        [Allocation {
            new: 0,
            old: raw.new,
            bytes: 0,
            ..*raw
        }],
        "{rows} rows: the source must release its retained input after the last callback"
    );

    let mut control = lines.skip_while(|line| *line != "slab-trace control");
    assert_eq!(control.next(), Some("slab-trace control"));
    let control = worker_requests(
        raw.thread,
        &until(&mut control, "slab-trace control returned"),
    );
    assert_eq!(
        control.len(),
        4,
        "trace must observe all four empty workers"
    );
    assert_eq!(
        parallel_workers, control,
        "{rows} rows: four Q4_K workers must allocate exactly the empty-worker bookkeeping"
    );
}

fn assert_payload(rows: usize, slab: usize, raw: Allocation, events: &[Allocation]) {
    let mut live = BTreeMap::from([(raw.new, raw)]);
    let mut peak = raw.bytes;
    let mut requests = Vec::new();
    // The smallest coordinator payload is one encoded row. Its smaller allocations
    // cover the thread runtime and output writer. Track worker lifetimes at every size.
    let is_payload =
        |event: &Allocation| event.thread == raw.thread && event.bytes >= ENCODED_ROW_BYTES;
    for &event in events {
        live.remove(&event.old);
        if event.new != 0 && (is_payload(&event) || event.thread != raw.thread) {
            assert!(
                live.insert(event.new, event).is_none(),
                "duplicate allocation: {event:?}"
            );
            if is_payload(&event) {
                requests.push(event.bytes);
                peak = peak.max(
                    live.values()
                        .filter(|e| is_payload(e))
                        .map(|e| e.bytes)
                        .sum(),
                );
            }
        }
    }
    assert_eq!(
        live,
        BTreeMap::from([(raw.new, raw)]),
        "{rows} rows, slab {slab}: temporary storage survived the callback"
    );
    requests.sort_unstable();
    assert_eq!(
        requests,
        [slab * ENCODED_ROW_BYTES, slab * DECODED_ROW_BYTES],
        "{rows} rows, slab {slab}: expected one F32 buffer and one encoded destination"
    );
    let expected_peak = match slab {
        4 => 67_105_920,
        1 => 32_114_976,
        _ => unreachable!(),
    };
    assert_eq!(
        peak, expected_peak,
        "{rows} rows, slab {slab}: live payload peak"
    );
    assert!(
        peak <= MAX_PAYLOAD,
        "{rows} rows, slab {slab}: peak payload {peak} exceeds 64 MiB"
    );
}
